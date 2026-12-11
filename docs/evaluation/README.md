# Manual NAO Control evaluation protocol

This protocol supports the proposal's functionality, responsiveness, reliability,
and visual-feedback evaluation. Start in simulation while physical robot access
is unavailable. Keep preliminary observations separate from controlled trials.
See [the integration observation](INTEGRATION_RESULTS.md).

## 1. Record the environment

Before each session record: session ID, date/time/time zone, Windows and Pop!_OS
versions, Python/Qt/qi versions where applicable, commit hashes on both machines,
VirtualBox networking, endpoints, display size, source type, camera resolution/rate,
microphone model/location, speech language, confidence threshold, and background
noise description. Note whether the camera is off, local, or remote synthetic.
Use a text file alongside the session CSV. Do not store credentials or raw audio.

Both terminals are required for the combined remote condition:

```bash
# Pop!_OS terminal 1
python -B -m robot_services.simulation_rpc serve --host 0.0.0.0

# Pop!_OS terminal 2
python -B -m robot_services.camera_stream --host 0.0.0.0 --source synthetic
```

Use the documented NAT rules: simulation 8765, camera 8766. Confirm a short
connection/preview check before collecting results. A startup/configuration
failure is recorded separately; it must not silently disappear from results.

## 2. Begin with one condition

First condition: remote simulation plus remote synthetic camera, 320x240 at
requested 5 frames/s. Plan five trials per command for manual control and five
per phrase for voice: 35 manual and 35 voice trials, 70 total. This is a project
starting protocol, not a statistically validated sample-size calculation.

Commands/phrases: walk forward, walk backward, turn left, turn right, stop,
sit down, stand up. Use the corresponding buttons for manual trials. Shuffle or
rotate the order and save the actual order to avoid testing one phrase only at
the beginning or end. Take breaks and record changes to the setup.

Prepare a repeatable precondition outside the scored trial:

- Walking/turning: connected, idle, observed simulated Stand.
- Stop: start the same forward movement and let it run for one second before the
  scored Stop. Record preparation separately. Success means travel halts and the
  simulation settles into standing without later drift.
- Sit: idle Stand; Stand: idle Sit.

For each trial record the intended command before issuing it. For voice, click
Speak Command, wait for Listening, then say the intended phrase once. Record
exact displayed recognition/confidence and the action. A missed phrase is a
failed attempt, not a reason to overwrite the row. A retry gets a new trial ID.
Do not issue another scored command until the previous trial is classified.

## 3. Trial outcomes

Copy trials_template.csv to a session-specific filename. It is intentionally
header-only; no example data or manufactured measurements are included.

- session_id/trial_id: unique identifiers; trial IDs must not be reused for retries.
- condition: remote_camera_on initially; later local_camera_off or remote_camera_off.
- input_method: manual or voice.
- intended_command/precondition: set before the attempt.
- recognized_phrase/confidence: voice only; confidence as 0..1, blank if absent.
- recognition_result: correct, wrong, no_recognition, low_confidence, cancelled,
  or not_applicable. Correctness compares the displayed phrase with intended speech.
- action_result: correct, wrong, no_action, blocked, connection_error, or cancelled.
- timing_method: instrumented, video_review, or not_measured.
- response_ms: command issue to first observable corresponding action; blank unless
  measured using a defined timing method. For voice, also distinguish recognition
  delay from command execution; do not combine them without labeling the interval.
- completion_ms: command issue to verified posture/Stop completion; walking/turning
  are continuous, so leave this blank for a start command.
- displayed_fps: sampled GUI reading, not network latency or full-session statistics.
- observed_freeze_count: count only while actively observing under a defined freeze
  rule; blank when not assessed. For the initial protocol, a freeze is no visible
  change in the synthetic pattern for more than one second while streaming.
- evidence_file/notes: saved console log/capture paths, errors, retries, and changes.

Existing console timestamps are rounded to seconds and do not measure precise
latency. The current GUI does not export the timing fields automatically. Leave
those fields blank for this first functional trial unless a timing method is
available. A later instrumentation checkpoint should use a monotonic clock for
command receipt/start/completion and keep acquisition/display clocks distinct.
Any video-based timing requires a separately recorded, explicitly chosen method.

## 4. Camera and recovery scenarios

Record separate scenario IDs and outcomes, not extra command recognition trials:

1. Stream for five minutes while exercising manual and voice commands. Sample
   displayed FPS every 30 seconds. Record observed freezes and errors; do not
   infer total dropped frames from GUI FPS alone.
2. Capture while simulated movement is active. Confirm the PNG opens, has expected
   dimensions, and shows the synthetic source; record the file path.
3. Stop/restart the preview five times. Confirm image clearing and new frame
   delivery each time; log any refused/transient restart as an outcome.
4. Disconnect simulation while camera runs, then reconnect. Confirm camera
   independence and unavailable telemetry while disconnected.
5. Stop the camera server while simulation runs. Confirm camera error/clearing,
   continued simulation command handling, and no automatic camera reconnect.
6. Stop the simulation server while camera runs. Confirm simulation disconnect,
   stale telemetry clearing, and continued preview.
7. Close/reopen the GUI and check both servers can accept a fresh client.

## 5. Compare conditions after the first session

Repeat the same command protocol with remote simulation/camera off and local
simulation/camera off. Keep trial order/preconditions and microphone conditions
as consistent as possible. Report differences as observations; without comparable
timing measurements do not claim a camera latency effect or equivalence.

## 6. Summarize measured results

Keep denominators explicit and separate methods/conditions/commands:

- Manual functional success: correct action trials / eligible manual attempts.
- Voice recognition: correctly recognized intended phrases / eligible voice attempts;
  include no-recognition and low-confidence failures in the denominator.
- Voice end-to-end success: correct action trials / eligible voice attempts.
- Report wrong recognition, wrong action, blocked, and connection-error counts.
  Predeclare how cancelled or setup-invalid trials are excluded; retain those rows.
- For measured response/completion time, report the measured sample count, median,
  range, and measurement method. Do not treat blank timing values as zero.
- For camera results, report observation duration, sampled FPS range, observed
  freezes, capture checks and recovery outcomes. End-to-end camera latency requires
  a separate method and clock alignment; displayed FPS is not latency.

Keep exploratory sessions, controlled simulation results, mocked SDK tests, and
future physical-robot results in separate sections of the final report. Usability
can begin with an operator task walkthrough and recorded difficulties; it is not
an independent user study or evidence of general user satisfaction.

## Next implementation checkpoint

After reviewing the first recorded trials, add timing/event export instrumentation
if needed. Do not change confidence thresholds or movement timing midway through
an evaluation session without recording a new condition/version.

## Automated GUI-command runner

`tools/evaluate_manual.py` runs the manual command paths programmatically in an
isolated offscreen Qt view with localhost TCP simulation and synthetic camera
servers. It does not control the operator's open GUI, contact Pop!_OS, import the
physical SDK, open a webcam, or record/recognize speech. Do not pool its results
with human button trials or voice-recognition accuracy.

```powershell
.\.venv\Scripts\python.exe -B tools/evaluate_manual.py --output docs/evaluation/results/NEW_SESSION --soak-seconds 300
```

The output directory must not exist, preserving previous results. Five repetitions
of seven commands are shuffled using seed 80 by default. Preparation is outside
scored timing. Programmatic QML button signals exercise the actual controller and
network service paths but do not test mouse hit targets, human reaction, visual
quality, or usability. The offscreen rendering environment may differ from the
interactive desktop. Services share the runner's asynchronous worker on Windows;
this is a separate condition from the Pop!_OS VM deployment.

The CSV uses `manual_automated` and `automated_windows_localhost_camera_on` to
identify this condition. Times use a monotonic clock from button invocation to
the first corresponding change observed in the GUI state, and, where applicable,
GUI-observed completion. Remote command serialization and Qt polling/scheduling
are included. In particular, posture updates may not be observable until the
blocking remote operation completes. These values are not SDK execution-start
latencies or physical robot response measurements. An eight-second observation
timeout classifies a trial as unsuccessful; preparation failures remain in the
CSV with an error note. Continuous-motion trials have no completion time.

The runner also observes new frame sequences for at least the requested duration,
captures an image while moving, checks five preview Stop/restart cycles, and
exercises independent connection loss/recovery. Sequence observation detects
transport/delivery gaps, not actual screen presentation or every dropped camera
frame. It saves trials.csv, console.log, summary.json, and a capture PNG.
The summary's frame-gap measurements cover sampled delivery throughout the run;
intentional stopped periods are excluded where the Qt observer sees the stopped
state. They are not end-to-end image latency. GUI FPS samples are cumulative
delivery averages. Real speech and physical NAO operation remain separate tests.

## Synthetic-audio voice runner

See [synthetic-audio speech evaluation](SYNTHETIC_VOICE.md) for an optional 35-command
and six-negative WAV trial set. This uses genuine recognition when Windows speech
components are accessible, but does not replace the 35 human spoken trials.

## VM camera-performance session

Use the [GUI camera recorder](CAMERA_RECORDER.md) for a five-minute Windows-to-Pop!_OS
run with exported delivery statistics. The 35 real microphone trials are deferred
at the operator's request; they must not be counted as completed evaluations.
