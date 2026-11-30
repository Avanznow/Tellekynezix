# Automated command evaluation results

## Reportable remote-TCP session

Run automated-localhost-003 uses an isolated offscreen Windows Qt view and actual
localhost TCP connections to simulation and synthetic camera services. The runner
explicitly selects and verifies Remote simulation. No physical robot, microphone,
webcam, Pop!_OS VM connection, or human mouse interaction was involved.

All 35 command trials succeeded: five per command. They are automated functional
results, not human usability or speech-recognition accuracy results.

| Command | Correct / attempts | Median GUI-observed response (ms) | Response range (ms) |
|---|---|---|---|
| walk forward | 5 / 5 | 86.2 | 31.1-136.8 |
| walk backward | 5 / 5 | 96.7 | 24.3-158.3 |
| turn left | 5 / 5 | 73.1 | 18.0-85.2 |
| turn right | 5 / 5 | 79.2 | 59.3-119.2 |
| stop | 5 / 5 | 392.7 | 380.7-398.8 |
| sit down | 5 / 5 | 2030.0 | 2023.4-2035.9 |
| stand up | 5 / 5 | 2030.1 | 2014.2-2041.4 |

Times run from programmatic QML button invocation to the first corresponding
change observed in GUI state, using a monotonic clock. They include Qt scheduling
and polling plus serialized RPC waits. Posture changes can become observable only
when the remote posture request completes; do not call these physical or SDK
execution-start response times. Raw completion times are retained in the CSV.

## Camera and connection scenarios

All seven post-trial scenarios passed:

- capture during movement.
- five camera stop/restarts.
- simulation disconnect leaves camera active.
- camera server loss clears preview.
- simulation remains usable after camera loss.
- explicit restart after camera server recovery.
- simulation server loss leaves camera active.

The reportable run observed continuous camera delivery for about 59.1 seconds during
command trials. Its maximum sampled inter-frame gap across observed delivery
was 239.5 ms, with zero sampled gaps over one second.
This is sequence-arrival observation, not screen-presentation continuity or
end-to-end camera latency. The five restart cycles deliberately interrupted video.

## Earlier runs and discovered issue

Run 001 recorded a five-minute synthetic-camera baseline near 5 delivered frames/s
with no observed sequence gap over one second. Its simulation was actually local
in-process because the first runner version failed to set the GUI selector.
Run 002 also used that unintended backend. Neither run is counted as remote-TCP
evaluation. Their original data and failures are retained, including the restart
failure and the server-loss timeout caused by that evaluator setup error.

The rapid restart check exposed an application lifecycle issue: waiting before
reading the next request/EOF could keep the previous client registered after Stop.
The camera server now reads the request/EOF promptly, applies rate limiting before
acquisition, and checks the viewer is still connected before taking another frame.
A five-restart Qt regression check passes, as does the corrected evaluator run.

See [run provenance and exclusions](RUN_NOTES.md) for the complete audit trail.
The five-minute baseline preceded this lifecycle fix; the post-fix reportable
remote session is shorter and is not described as a five-minute remote soak.

## Evidence

- [Reportable trial CSV](automated-localhost-003/trials.csv)
- [Machine-readable summary](automated-localhost-003/summary.json)
- [Console log](automated-localhost-003/console.log)
- [Synthetic capture during movement](automated-localhost-003/moving-capture.png)
- [Executed runner snapshot](automated-localhost-003/runner_snapshot.py)
- [Camera source snapshot](automated-localhost-003/camera_stream_snapshot.py)

Runner snapshot SHA-256: a75a4351a2f435d97efbfb12d98c0b69035186b7e9a98133f0638466fd095928.

## Still pending

The 35 real spoken-command trials, formal usability judgments, Pop!_OS performance
measurements, and physical NAO validation remain separate work. Do not fill voice
rows with injected command text or pool exploratory and controlled observations.

## Regression verification

After the lifecycle fix and the new rapid-restart regression check, the full
Windows automated suite passed: 191 tests. This suite does not include the
35 evaluation rows as unittest test cases; they are separate recorded trials.
