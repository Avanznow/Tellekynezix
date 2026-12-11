# Hardware readiness and first connection

This tool prepares the Pop!_OS connector for a later physical NAO session.
It does not certify robot safety or compatibility. Offline mode is the default.
The Windows GUI still uses local or remote simulation; hardware GUI control and
NAO camera streaming are not enabled by this checker.

## Offline preparation (no robot required)

On Pop!_OS, activate the environment and enter the repository:

```bash
cd ~/Avatar-Elias-Fork-SE699
source ~/nao-qi-test/bin/activate
python -B tools/robot_readiness.py
```

The report identifies the OS, architecture, and Python version, imports `qi`,
and constructs an unconnected session. To validate planned settings without
connecting, add `--host ROBOT_IP --port 9559`. A successful offline report still
labels physical compatibility and robot connection NOT TESTED.

The planned deployment is Pop!_OS Linux x86-64. Other platforms produce a warning;
that warning is not a claim that a platform is incompatible. Missing `qi` is a
failure for the active runtime; activate the verified environment before installing
anything. Session creation does not verify robot firmware compatibility.

## First physical connection

1. Record robot model, firmware version, robot IP, connector OS, Python and `qi`
   versions. Confirm the IP identifies the intended robot with the lab supervisor.
2. Confirm the Pop!_OS VM can reach the robot network. VirtualBox NAT forwarding
   for the simulation server is a different connection from guest-to-robot access.
   Agree on NAT or bridged configuration with the lab; do not assume that the
   simulation address `127.0.0.1:8765` is the robot endpoint.
3. Confirm the robot is in the supervised test area and follow the lab's power,
   support, and emergency-stop procedures before any later motion testing.
4. Run the explicit read-only check, replacing `ROBOT_IP`:

   ```bash
   python -B tools/robot_readiness.py --mode read-only --host ROBOT_IP --port 9559
   ```

5. Save a machine-readable report if needed:

   ```bash
   python -B tools/robot_readiness.py --mode read-only --host ROBOT_IP --json > nao-readiness.json
   ```

6. Review battery and sensor quality. Charging state is currently unknown in
   hardware telemetry. Service presence does not confirm sensor freshness,
   correct camera formats, balance, or permission to move. Missing ALBattery or
   ALMemory is a failure; missing posture/motion/video services is a warning
   identifying a blocker for those later features.
7. Check continuous read-only readings separately:

   ```bash
   python -B tools/robot_diagnostics.py --mode hardware --host ROBOT_IP --count 5
   ```

8. Resolve failures and document warnings before proceeding. Future stages are
   onboard camera validation, supervised posture testing, then walking/turning.
   These stages require separate implementations/validation and are not performed
   by the readiness command. Record outcomes and do not replay failed commands.

## Report semantics and time limits

- PASS: the particular check succeeded, not a global permission to move.
- WARNING: partial data, missing optional service, or deployment difference.
- FAIL: failed SDK import/session, connection, required service, invalid sensor,
  or cleanup failure. Exit code 1.
- NOT TESTED: no evidence was collected for that capability.
- Exit code 0 means no FAIL entries; warnings and untested capabilities remain.
- Invalid arguments return 2; `--mode read-only` requires `--host`.
- `--timeout` is a per-operation limit in seconds (default 5).
- The SDK probe runs in a child process, bounded overall by `15 + 30 * timeout`
  seconds, including native import/session hangs. A killed or crashed process
  reports failure; it cannot guarantee native or remote cleanup.
- No automatic retries, fallback to simulation, posture commands, walking,
  turning, sonar activation, camera subscription, or audio capture are performed.

`ALBattery` and `ALMemory` support existing diagnostics. Resolving
`ALRobotPosture`, `ALMotion`, and `ALVideoDevice` only establishes service
availability for future integration. It does not call their control methods.

## Automated verification

```bash
python -B -m unittest discover -s tests -p test_readiness.py -v
```

Mocked SDK/service tests cover missing SDKs, service lookup, failure and timeout
reporting, cancellation, cleanup, and the absence of actuation. The real offline
check should also be run inside the Pop!_OS environment. Physical firmware and
sensor validation remain pending until a robot is available.
