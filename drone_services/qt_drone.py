"""Drone state for the Manual Drone Control tab, exposed to QML as ``drone``.

The Tello itself, its command queue and the worker thread stay in
``BrainwavesBackend`` (GUI5.py); this object mirrors their state on the GUI
thread so the tab can enable buttons, highlight the running command, show a
connection badge and telemetry, drive the 3D preview and accept voice commands,
the same way ``naoSimulation`` does for the NAO tab.

Thread model: the drone worker thread reports through ``notify()``, which emits
``_event``; that signal is delivered on the GUI thread (the controller lives
there), where ``_on_event`` updates the properties and emits ``changed``.
"""

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot

from robot_services.qt_voice import VoiceController

from .voice_commands import PHRASES, resolve_command

MOVE_ACTIONS = ("up", "down", "forward", "backward", "left", "right")
AIRBORNE_ACTIONS = MOVE_ACTIONS + ("turn_left", "turn_right", "flip_forward", "flip_back",
                                   "flip_left", "flip_right", "go_home")

# Tello state-stream fields -> (telemetry key, unit, scale)
_STATE_FIELDS = {
    "bat": ("battery", "%", 1.0),
    "h": ("height", "cm", 1.0),
    "time": ("flight_time", "s", 1.0),
    "temph": ("temperature", "°C", 1.0),
    "baro": ("barometer", "cm", 1.0),
    "pitch": ("pitch", "deg", 1.0),
    "roll": ("roll", "deg", 1.0),
    "yaw": ("yaw", "deg", 1.0),
    "tof": ("tof", "cm", 1.0),
}


class DroneController(QObject):
    changed = Signal()
    logMessage = Signal(str)
    # A command the aircraft (or the simulation) is now carrying out: the 3D preview animates it.
    commandStarted = Signal(str, int)
    _event = Signal(str, object)   # worker thread -> GUI thread

    def __init__(self, backend, parent=None):
        super().__init__(parent)
        self._backend = backend
        self._hardware_connected = False
        self._simulation_only = False
        self._pending = False          # a connect is in flight
        self._flying = False
        self._busy = False             # the worker is executing a command
        self._current_action = ""
        self._queued = 0
        self._host = "192.168.10.1"
        self._battery = None
        self._telemetry = {}
        self._generation = 0           # bumps on connect/disconnect; the voice controller cancels on change
        self._event.connect(self._on_event)
        self._poll = QTimer(self)
        self._poll.setInterval(1000)
        self._poll.timeout.connect(self._poll_telemetry)
        self._highlight = QTimer(self)
        self._highlight.setSingleShot(True)
        self._highlight.timeout.connect(self._clear_simulated_action)
        self._voice = VoiceController(self, phrases=PHRASES, target_name="the drone")

    # ------------------------------------------------------------------ worker-thread entry point
    def notify(self, kind, payload=None):
        """Thread-safe: queue a state event for the GUI thread."""
        self._event.emit(kind, payload)

    def _on_event(self, kind, payload):
        if kind == "connected":
            self._hardware_connected = True
            self._pending = False
            self._battery = payload
            self._generation += 1
            self._poll.start()
            self._poll_telemetry()
        elif kind == "disconnected":
            self._hardware_connected = False
            self._pending = False
            self._flying = False
            self._battery = None
            self._telemetry = {}
            self._generation += 1
            self._poll.stop()
        elif kind == "connect_failed":
            self._pending = False
        elif kind == "flying":
            self._flying = bool(payload)
        elif kind == "busy":
            self._busy = True
            self._current_action = payload or ""
        elif kind == "idle":
            self._busy = False
            self._current_action = ""
        elif kind == "queued":
            self._queued = int(payload or 0)
        elif kind == "started":
            action, distance = payload
            self.commandStarted.emit(action, int(distance or 0))
        self.changed.emit()

    # ------------------------------------------------------------------ properties
    @Property(bool, notify=changed)
    def hardwareConnected(self):
        return self._hardware_connected

    @Property(bool, notify=changed)
    def simulationOnly(self):
        return self._simulation_only

    @Property(bool, notify=changed)
    def connected(self):
        """Commands are accepted: a Tello is linked, or the tab runs in simulation only."""
        return self._hardware_connected or self._simulation_only

    @Property(bool, notify=changed)
    def pending(self):
        return self._pending

    @Property(bool, notify=changed)
    def flying(self):
        return self._flying

    @Property(bool, notify=changed)
    def busy(self):
        return self._busy

    @Property(str, notify=changed)
    def currentAction(self):
        return self._current_action

    @Property(int, notify=changed)
    def queued(self):
        return self._queued

    @Property(str, notify=changed)
    def host(self):
        return self._host

    @Property(str, notify=changed)
    def statusText(self):
        if self._pending:
            return "Connecting..."
        if self._simulation_only:
            return "Simulation: " + ("flying" if self._flying else "landed")
        if not self._hardware_connected:
            return "Disconnected"
        return "Flying" if self._flying else "Ready"

    @Property("QVariantMap", notify=changed)
    def telemetry(self):
        return dict(self._telemetry)

    @Property(QObject, constant=True)
    def voice(self):
        return self._voice

    @Property("QStringList", constant=True)
    def voicePhrases(self):
        return list(PHRASES)

    # ------------------------------------------------------------------ commands from QML
    @Slot(str)
    def send(self, action):
        """One manual-control action, the same strings the tab's buttons always sent."""
        if self._simulation_only:
            self._simulate(action, self._backend.step_cm)
            return
        if action == "connect":
            self.connectHardware(self._host)
        elif action == "takeoff":
            self._backend.takeoff()
        else:
            self._backend.doDroneTAction(action)

    @Slot(str)
    def connectHardware(self, host):
        if self._hardware_connected or self._pending or self._simulation_only:
            return
        host = (host or "").strip() or self._host
        if not self._backend.set_drone_host(host):
            return
        self._host = host
        self._pending = True
        self.changed.emit()
        self._backend.doDroneTAction("connect")

    @Slot()
    def disconnectHardware(self):
        if not self._hardware_connected:
            return
        self._backend.disconnect_drone()

    @Slot(bool)
    def setSimulationOnly(self, enabled):
        enabled = bool(enabled)
        if enabled == self._simulation_only or self._hardware_connected or self._pending:
            return
        self._simulation_only = enabled
        self._flying = False
        self._current_action = ""
        self._generation += 1
        self._backend.log_flight("Simulation only: commands animate the preview and are not sent to the drone"
                                 if enabled else "Tello hardware mode")
        self.changed.emit()

    @Slot()
    def stop(self):
        """Drop every queued command and hold the aircraft where it is."""
        if self._simulation_only:
            self._backend.log_flight("Simulation: stop")
            self.commandStarted.emit("stop", 0)
            return
        self._backend.stop_drone()

    @Slot(str, result=bool)
    def executeVoiceCommand(self, phrase):
        command = resolve_command(phrase)
        if command is None or not self.connected or self._pending:
            self.logMessage.emit(f"Voice command rejected: {phrase!r}.")
            return False
        kind, action = command
        if kind == "stop":
            self.logMessage.emit(f"Voice recognized: {phrase}.")
            self.stop()
            return True
        if kind == "connect":
            self.logMessage.emit(f"Voice command unavailable: {phrase!r} (already connected).")
            return False
        if kind == "takeoff" and self._flying:
            self.logMessage.emit("Voice command unavailable: already flying.")
            return False
        if kind in ("land", "move") and not self._flying:
            self.logMessage.emit(f"Voice command unavailable in current state: {phrase!r} (take off first).")
            return False
        self.logMessage.emit(f"Voice recognized: {phrase}.")
        self.send(action)
        return True

    # ------------------------------------------------------------------ simulation only
    def _simulate(self, action, distance):
        """Mirror the command in the preview without touching the aircraft."""
        if action == "connect":
            return
        if action == "takeoff":
            if self._flying:
                self._backend.log_flight("Simulation: already flying")
                return
            self._flying = True
        elif action == "land":
            if not self._flying:
                self._backend.log_flight("Simulation: already landed")
                return
            self._flying = False
        elif action in AIRBORNE_ACTIONS and not self._flying:
            self._backend.log_flight(f"Simulation: take off first ({action})")
            return
        elif action == "stream":
            self._backend.log_flight("Simulation: no video stream; use the camera panel's test feed")
            return
        label = f"{action} {distance} cm" if action in MOVE_ACTIONS else action
        self._backend.log_flight(f"Simulation: {label}")
        self._current_action = action
        self._highlight.start(900)
        self.changed.emit()
        self.commandStarted.emit(action, int(distance if action in MOVE_ACTIONS else 0))

    def _clear_simulated_action(self):
        self._current_action = ""
        self.changed.emit()

    # ------------------------------------------------------------------ telemetry
    def _poll_telemetry(self):
        tello = getattr(self._backend, "tello", None)
        if tello is None or not self._hardware_connected:
            return
        try:
            state = tello.get_current_state() or {}
        except Exception:
            state = {}
        telemetry = {}
        for field, (key, unit, scale) in _STATE_FIELDS.items():
            value = state.get(field)
            if isinstance(value, (int, float)):
                telemetry[key] = {"value": float(value) * scale, "unit": unit}
        speed = [state.get(k) for k in ("vgx", "vgy", "vgz")]
        if all(isinstance(v, (int, float)) for v in speed):
            telemetry["speed"] = {"value": float(sum(v * v for v in speed)) ** 0.5, "unit": "cm/s"}
        if "battery" not in telemetry and isinstance(self._battery, (int, float)):
            telemetry["battery"] = {"value": float(self._battery), "unit": "%"}
        if telemetry != self._telemetry:
            self._telemetry = telemetry
            self.changed.emit()
