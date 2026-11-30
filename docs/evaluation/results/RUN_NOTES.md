# Automated run provenance and exclusions

Do not pool these runs or replace failed observations with later passes.
Each directory retains its raw CSV, console log, JSON summary, capture image
when available, and source snapshots for the evaluator and camera server.

- automated-localhost-001: the initial evaluator did not set the QML backend
  selector. Connecting selected local in-process simulation, despite the CSV's
  intended localhost-TCP condition label. Its 35 functional trials are local-mode
  observations, not remote-TCP results. The camera used real localhost TCP and
  stayed active for a five-minute observation; FPS samples reach 300.004 seconds,
  around 5 delivered frames/s, with no observed sequence gap above one second.
  A rapid camera restart failed and later dependent checks did not complete.
  The summary's fatal-error path reports 309.591 seconds, including subsequent
  scenario time; use the 300-second observation samples for the five-minute check.
- automated-localhost-002: after correcting camera restart handling, all 35
  commands, capture, five restart cycles, and simulation-disconnect/camera
  independence checks passed. However the original backend-selection error was
  still present. The final server-loss wait therefore timed out because the
  in-process simulation had no connection to the test TCP server. The scenario
  labeled simulation remains usable after camera loss only checked existing
  posture state in this version; it is not a verified new-command trial.
  Exclude this run from remote-TCP performance results.
- automated-localhost-003: explicitly sets Remote simulation and its endpoint
  in the GUI and asserts the actual controller mode after connection. This is
  the reportable remote-TCP condition. It repeats all 35 trials and recovery
  scenarios; use its final summary for actual outcomes. The extra soak is zero,
  so the five-minute observation is not claimed for this remote condition.

The camera fix avoids waiting out another frame-rate interval before reading
viewer EOF and checks for a closed viewer before acquiring another frame.
The evaluator now stops dependent scenarios after a failed prerequisite and
records the observed simulation backend. Its post-camera-loss command check
issues new Sit and Stand requests rather than rechecking an already-held posture.

These are offscreen Windows tests against localhost services, not tests across
VirtualBox/Pop!_OS, human interaction trials, speech recognition, or physical NAO
validation. Console text contains no audio recordings. Timing is GUI-observed
state latency with polling and RPC serialization, not physical response time.

## Synthetic-audio sessions

See [synthetic-audio results](SYNTHETIC_VOICE_RESULTS.md) for the separately
executed normal-PowerShell run synthetic-voice-00 (35 command and six negative
trials), the two excluded blocked attempts, and stimulus/source verification.
These are distinct from both microphone trials and remote manual evaluation.
