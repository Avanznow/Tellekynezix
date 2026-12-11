# Opt-in physical movement adapter

`QiMotionService` extends `QiRobotService` in a separate module. Nothing in the
GUI, diagnostics, readiness CLI, or simulation RPC server enables this adapter.
Import and construction do not connect or send movement commands. Physical
NAO validation is pending; mocked tests establish only software behavior.

## Configuration and commands

Constructor options include the base host/port/timeout/session_factory settings,
`enable_motion=False`, `max_speed=0.2`, and `enable_posture=False`.
Motion must be explicitly enabled. The normalized cap must be finite and in
(0, 1]; requested speed must also be finite and in (0, 1]. Their product is sent
to the SDK. The 0.2 cap is a project testing default, not a manufacturer-certified
safe speed or a value measured in metres per second.

`get_motion_capabilities()` returns no actions when disabled; otherwise it returns
forward, backward, turn_left, and turn_right. `start_motion(command, speed=0.5)`
uses ALMotion.moveToward with these normalized robot-frame velocities:

| Command | X | Y | Theta |
|---|---|---|---|
| forward | +speed * cap | 0 | 0 |
| backward | -speed * cap | 0 | 0 |
| turn_left | 0 | 0 | +speed * cap |
| turn_right | 0 | 0 | -speed * cap |

Before starting, the adapter observes ALMotion.moveIsActive and reads
ALRobotPosture.getPosture. Stand or StandInit must be observed. It does not call
wakeUp, moveInit, change stiffness, automatically stand, or disable SDK protection.
A posture observation alone does not certify balance or physical readiness.
Movement that the SDK reports active without a locally requested action is not
overwritten by start_motion.

Direction changes, including reselecting a direction, first call stopMove and
confirm moveIsActive is false, then recheck posture and send the new request.
Concurrent start/posture requests are rejected; Stop waits for an in-flight
operation and its bounded SDK timeout. Stop is not a physical emergency-stop
mechanism and must not replace the lab's robot safety procedures.

## Stop and uncertainty

`stop_motion()` calls stopMove once and requires a true SDK completion result
plus a separate false moveIsActive observation. It sends no Stand posture.
Missing/invalid replies, exceptions, cancellation, timeouts, and connection loss
must not be interpreted as a confirmed physical stop.

Actuation is never retried automatically. An uncertain state blocks new starts
and posture changes. Explicit successful Stop clears that local uncertainty.
Observing inactive by itself does not clear the uncertainty latch, because an
older timed-out request may still be unresolved. SDK observation is not proof
of physical safety or a guarantee against another controller's later commands.

`disconnect()` attempts one verified walking stop if this adapter has requested,
observed, or unresolved motion, then closes the session even if stopping fails.
Failure propagates and remains recorded; connection closure alone cannot stop
or verify physical motion. If disconnection is cancelled while waiting for an
operation, it closes locally and retains unknown movement status. Native
cancellation and cleanup remain best effort. Reconnection never replays commands
and does not clear unresolved movement automatically.

## Hardware activity state

`get_motion_state()` returns HardwareMotionState rather than the simulation's
MotionState. It contains:

- requested_action: latest locally accepted action, or None after verified Stop.
- active: latest SDK walking activity, or None without reliable observation.
- uncertain: failure latch requiring explicit verified Stop.
- observed_at: UTC acquisition time, or None when only command acceptance exists.

After start acknowledgement, active is None: accepting a request does not prove
that the robot moved. `get_motion_state()` makes a separate activity observation.
During another operation it returns the cached state, whose timestamp is not
refreshed. `last_motion_state` exposes that cached report after connection loss.
No coordinates, heading, gait animation, or simulated sensor values are invented.
A requested action is not a measured direction, distance, or velocity.

## Verification and staged use

```bash
python -B -m unittest discover -s tests -p test_qi_motion.py -v
```

Tests inject SDK-shaped futures and services. They cover all four directions,
normalized speed limits, opt-in behavior, posture prerequisites, ordered switching,
verified stopping, uncertain completion, late replies, concurrent commands,
connection loss, cancellation, and cleanup without contacting a robot.

Use the [readiness checklist](READINESS.md) before any future physical trial.
Hardware GUI integration and watchdog/command-expiry behavior are not provided
by this checkpoint. Continuous motion can persist after network loss. Before
unattended or remote deployment, define robot-side ownership and stopping policy
and validate it on the target firmware with the lab supervisor.

## API reference

The mapping and stop semantics follow the official
[NAOqi 2.8 locomotion API](https://doc.aldebaran.com/2-8/naoqi/motion/control-walk-api.html).
Actual firmware/SDK compatibility remains to be verified.
