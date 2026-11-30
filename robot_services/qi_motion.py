"""Opt-in physical locomotion adapter. No GUI or network server enables this.

NAOqi 2.8 moveToward uses normalized velocities, not m/s. Physical testing pending.
"""
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import math

from .errors import RobotBusyError, RobotConnectionError, RobotServiceError, UnsupportedOperationError
from .models import HardwareMotionState
from .qi_service import QiRobotService


class QiMotionService(QiRobotService):
    """Add locomotion with explicit enablement and a configurable normalized cap.

    The default cap of 0.2 is a project testing default, not a validated safe speed.
    Preparation is deliberate: observed Stand or StandInit is required. No wakeUp,
    stiffness changes, moveInit, autonomous posture, or killMove is performed.
    """
    COMMANDS = ("forward", "backward", "turn_left", "turn_right")

    def __init__(self, host, port=9559, timeout=5.0, *, enable_motion=False,
                 max_speed=0.2, session_factory=None, enable_posture=False):
        super().__init__(host, port, timeout, session_factory=session_factory,
                         enable_posture=enable_posture)
        if not isinstance(enable_motion, bool):
            raise ValueError("enable_motion must be a boolean")
        if (isinstance(max_speed, bool) or not isinstance(max_speed, (int, float))
                or not math.isfinite(max_speed) or not 0 < max_speed <= 1):
            raise ValueError("max_speed must be finite and in (0, 1]")
        self._enable_motion = enable_motion
        self._max_speed = max_speed
        self._motion_lock = asyncio.Lock()
        self._hardware_motion = HardwareMotionState()
        self._disconnecting = False

    def _enabled(self):
        if not self._enable_motion:
            raise UnsupportedOperationError("Hardware locomotion is not enabled")
        if self._disconnecting:
            raise RobotConnectionError("Hardware disconnection is in progress")
        return self._require_connection()

    def _mark_unknown(self):
        self._hardware_motion = replace(self._hardware_motion, active=None,
                                        uncertain=True, observed_at=None)

    async def _motion_call(self, session, method, *args):
        result = await self._call(session, method, *args)
        self._check_session(session)
        self._require_connection()
        return result

    async def _motion_proxy(self, session):
        return await self._motion_call(session, session.service, "ALMotion")

    async def _active(self, session, proxy):
        active = await self._motion_call(session, proxy.moveIsActive)
        if not isinstance(active, bool):
            raise RobotServiceError("SDK returned an invalid walking activity value")
        self._hardware_motion = replace(self._hardware_motion, active=active,
                                       observed_at=datetime.now(timezone.utc))
        return active

    async def get_motion_capabilities(self):
        return self.COMMANDS if self._enable_motion else ()

    @property
    def last_motion_state(self) -> HardwareMotionState:
        """Last report, available after disconnect; not a fresh observation."""
        return self._hardware_motion

    async def connect(self):
        if self._disconnecting or self._motion_lock.locked():
            raise RobotBusyError("Cannot connect while another operation is pending")
        return await super().connect()

    async def get_status(self):
        try:
            status = await super().get_status()
        except Exception:
            self._mark_unknown()
            raise
        if not status.connected and (self._hardware_motion.requested_action is not None
                                     or self._hardware_motion.active is True):
            self._mark_unknown()
        state = self._hardware_motion
        return replace(status, busy=status.connected and (status.busy or self._motion_lock.locked()
                       or state.uncertain or state.active is True or state.requested_action is not None))

    async def get_motion_state(self) -> HardwareMotionState:
        session = self._enabled()
        if self._motion_lock.locked():
            return self._hardware_motion
        async with self._motion_lock:
            try:
                proxy = await self._motion_proxy(session)
                await self._active(session, proxy)
                return self._hardware_motion
            except (Exception, asyncio.CancelledError):
                self._mark_unknown()
                raise

    async def _stop_locked(self, session, proxy):
        self._mark_unknown()
        result = await self._motion_call(session, proxy.stopMove)
        if result is not True:
            raise RobotServiceError("SDK did not confirm successful stopMove completion")
        if await self._active(session, proxy):
            raise RobotServiceError("SDK still reports walking active after stopMove")
        self._hardware_motion = HardwareMotionState(active=False,
                                    observed_at=datetime.now(timezone.utc))
        return self._hardware_motion

    async def start_motion(self, command, speed=0.5) -> HardwareMotionState:
        session = self._enabled()
        if command not in self.COMMANDS:
            raise UnsupportedOperationError(f"Unsupported hardware movement: {command!r}")
        if (isinstance(speed, bool) or not isinstance(speed, (int, float))
                or not math.isfinite(speed) or not 0 < speed <= 1):
            raise ValueError("speed must be finite and in (0, 1]")
        if self._motion_lock.locked() or self._posture_request is not None:
            raise RobotBusyError("Another operation is active or unresolved")
        if self._hardware_motion.uncertain:
            raise RobotBusyError("Movement completion is unknown; explicit verified Stop is required")
        async with self._motion_lock:
            try:
                proxy = await self._motion_proxy(session)
                active = await self._active(session, proxy)
                previous = self._hardware_motion.requested_action
                if active and previous is None:
                    raise RobotBusyError("SDK reports movement not initiated by this adapter")
                if previous is not None:
                    await self._stop_locked(session, proxy)
                posture = await self._motion_call(session, session.service, "ALRobotPosture")
                observed = await self._motion_call(session, posture.getPosture)
                if observed not in ("Stand", "StandInit"):
                    raise RobotBusyError("Prepare and verify Stand or StandInit before walking")
                value = speed * self._max_speed
                x, theta = {"forward": (value, 0.0), "backward": (-value, 0.0),
                            "turn_left": (0.0, value), "turn_right": (0.0, -value)}[command]
                self._hardware_motion = HardwareMotionState(command, uncertain=True)
                result = await self._motion_call(session, proxy.moveToward, x, 0.0, theta)
                if result is not None:
                    raise RobotServiceError("Unexpected moveToward acknowledgement; movement is unknown")
                self._hardware_motion = HardwareMotionState(command)
                return self._hardware_motion  # Accepted, not observed physical movement.
            except RobotBusyError:
                raise
            except (Exception, asyncio.CancelledError):
                self._mark_unknown()
                raise

    async def stop_motion(self) -> HardwareMotionState:
        session = self._enabled()
        async with self._motion_lock:
            try:
                self._check_session(session)
                proxy = await self._motion_proxy(session)
                return await self._stop_locked(session, proxy)
            except (Exception, asyncio.CancelledError):
                self._mark_unknown()
                raise

    async def set_posture(self, name, speed):
        if self._motion_lock.locked():
            raise RobotBusyError("A movement operation is pending")
        async with self._motion_lock:
            if self._enable_motion:
                session = self._enabled()
                state = self._hardware_motion
                if state.uncertain or state.requested_action is not None:
                    raise RobotBusyError("Stop and verify walking before changing posture")
                proxy = await self._motion_proxy(session)
                if await self._active(session, proxy):
                    raise RobotBusyError("SDK reports walking active")
            return await super().set_posture(name, speed)

    async def disconnect(self):
        if self._disconnecting:
            raise RobotBusyError("Disconnection is already in progress")
        self._disconnecting = True
        failure = None
        try:
            async with self._motion_lock:
                state = self._hardware_motion
                if self._session is not None and self._connected and (
                        state.requested_action is not None or state.active is True or state.uncertain):
                    try:
                        proxy = await self._motion_proxy(self._session)
                        await self._stop_locked(self._session, proxy)
                    except (Exception, asyncio.CancelledError) as exc:
                        self._mark_unknown()
                        failure = exc
                try:
                    await super().disconnect()
                except (Exception, asyncio.CancelledError) as exc:
                    self._mark_unknown()
                    if failure is None:
                        failure = exc
                if failure is not None:
                    raise failure
        except asyncio.CancelledError:
            self._mark_unknown()
            try:
                await super().disconnect()
            except Exception:
                pass  # Preserve cancellation; no claim of remote cleanup or stopping.
            raise
        finally:
            self._disconnecting = False
