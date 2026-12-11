# Pop!_OS deployment and first physical validation

This guide prepares the first supervised NAO session. All physical stages remain
unverified until performed on the actual robot. The tools do not certify balance,
safe speed, physical completion, or network-loss stopping.

## Before robot access

- Push/retrieve the reviewed branch; record the same commit on Windows and Pop!_OS.
- Pop!_OS: `cd ~/Avatar-Elias-Fork-SE699`, then
  `source ~/nao-qi-test/bin/activate`.
- Run `python -B tools/robot_readiness.py`. The verified development environment
  previously used Python 3.12.3, Linux x86-64 and qi 3.1.5; this does not establish
  firmware compatibility. Do not replace it by blindly installing the entire
  Windows application's dependency file in the connector environment.
- Keep simulation/camera networking separate: forwarded 8765 and 8766 are prototype
  service ports. The robot SDK endpoint normally uses robot IP:9559. Confirm the
  actual address/port with the lab and make sure the VM can reach that network.
- Prepare an output directory location and the hardware worksheet. No robot check
  has been run merely because mock tests pass.

## Session prerequisites

Identify the robot and its model/firmware locally, agree on exclusive control,
and follow the lab's supervision, test-area, support, power and emergency-stop
procedures. Resolve who can command the robot before enabling any physical stage.
The confirmation flags below record the operator's deliberate selection; they do
not verify lab conditions or prevent another controller from issuing commands.

Run ONE selected stage per command. Replace ROBOT_IP and use a NEW output folder
for every invocation. The inspection stage is the default:

```bash
python -B tools/validate_hardware.py --host ROBOT_IP --output validation/inspect-001
```

This reads ALSystem robotName/systemVersion, resolves known services, reads
telemetry, then disconnects. The robot model is not inferred from its name; record
it in the worksheet. Missing identity fields remain warnings; missing required
battery/memory services or invalid sensor data fail the report. Charging and sensor
freshness remain subject to the existing adapter limitations. No movement occurs.

## Camera stage

After reviewing inspection, explicitly acquire three frames without saving pixels:

```bash
python -B tools/validate_hardware.py --host ROBOT_IP --stage camera --supervised --confirm-host ROBOT_IP --camera 0 --output validation/camera-001
```

The source requests QVGA RGB, validates returned container/dimensions/timestamp/
payload size, releases frames and unsubscribes. The report stores frame headers
and hashes only. Repeated timestamps are warnings, not proof of fresh frames.
Use camera 1 for the bottom camera only as a separately selected test. Later GUI
streaming is documented in robot_services/REMOTE_CAMERA.md.

## Posture stage

Only after local readiness review, request ONE selected posture:

```bash
python -B tools/validate_hardware.py --host ROBOT_IP --stage posture --posture Stand --supervised --confirm-host ROBOT_IP --output validation/stand-001
```

Sit is a separate invocation. No automatic wakeUp, stiffness preparation, or
recovery posture is issued. Unverified/failed posture completion is a failed stage;
do not infer that cancellation or disconnection stopped a posture transition.

## Short movement stage

Only after posture, camera, supervision, and exclusive-control checks:

```bash
python -B tools/validate_hardware.py --host ROBOT_IP --stage move --command forward --duration 0.5 --speed 0.25 --supervised --confirm-host ROBOT_IP --output validation/forward-001
```

Choose backward, turn_left or turn_right only as separate reviewed trials. Duration
is bounded to (0, 1] seconds and requested speed to (0, 0.5]. QiMotionService also
applies its normalized cap of 0.2; these are project test limits, not validated safe
speeds. No physical distance is promised. The client waits AFTER request
acknowledgement, then requests and verifies a walking Stop. SDK/network delays can
extend actual movement beyond that wait. There is no robot-side command expiry or
network-loss watchdog. Do not use this as unattended remote control.

Explicit walking Stop can be selected separately:

```bash
python -B tools/validate_hardware.py --host ROBOT_IP --stage stop --supervised --confirm-host ROBOT_IP --output validation/stop-001
```

Stop verifies SDK walking inactivity, not physical balance or completion of every
kind of motion. It does not request Stand or kill movement. Adapter disconnect
also attempts to stop requested/observed/unresolved walking before closing, so it
can affect movement observed from another controller; exclusive lab control is
required. A broken connection may prevent every stop request from reaching NAO.

## Reports, failure handling and limitations

Each stage writes report.json before starting and updates it after cleanup,
including failures/cancellation. Do not edit failed reports into passes. Exit 0
means the selected software stage completed without a FAIL entry; warnings and
manual checks remain. Exit 1 means stage/cleanup failed; 2 invalid arguments or
output; 130 interrupted execution. Inspect reports locally before any next stage.

Native operations have per-SDK-call timeouts, but SDK import/session construction
can still block. Forced process termination may leave an initial running report
and unconfirmed remote activity. The tool is not an independent stopping system.
Posture cancellation, walking/network failure, camera subscribe timeout and native
cleanup can leave unknown remote outcomes. Movement and posture requests are not retried automatically. Cleanup may issue
another Stop after a failed Stop; each report identifies that possibility.
Use the lab's local procedures and investigate before attempting another trial.

Before Windows GUI hardware control is enabled, define and validate robot-side
command expiry/watchdog and ownership policy. This checkpoint deliberately leaves
the GUI and RPC server simulation-only for movement.

## Evidence worksheet and references

Fill in [the hardware worksheet](hardware_validation_worksheet.csv) with local
observations and a path to each stage's report. Keep mocked results, SDK responses,
operator observations and physical outcomes distinct.

- [ALSystem API](https://doc.aldebaran.com/2-8/naoqi/core/alsystem-api.html)
- [Motion adapter](../robot_services/MOTION.md)
- [Readiness checklist](../robot_services/READINESS.md)
