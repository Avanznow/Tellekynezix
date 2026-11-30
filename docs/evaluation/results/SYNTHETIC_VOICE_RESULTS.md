# Synthetic-audio recognition results

## Recorded run

Run synthetic-voice-00 was executed by the operator in normal Windows PowerShell.
The saved JSON, CSV and WAV manifest were reviewed directly, not inferred only
from the console screenshot. All 41 trial WAV hashes match saved synthetic audio.
The recognizer reported en-US; the production confidence threshold was 0.60.
No microphone, physical robot, external server or Pop!_OS VM was used in this run.

| Intended command | Correct recognition | Correct simulated action |
|---|---|---|
| walk forward | 5 / 5 | 5 / 5 |
| walk backward | 5 / 5 | 5 / 5 |
| turn left | 5 / 5 | 5 / 5 |
| turn right | 5 / 5 | 5 / 5 |
| stop | 5 / 5 | 5 / 5 |
| sit down | 5 / 5 | 5 / 5 |
| stand up | 5 / 5 | 5 / 5 |

All five unrelated phrases (open the calendar, purple sandwich, good morning,
play music, weather forecast) and the silence WAV were rejected without action.
There were zero false acceptances or evaluation errors in these six negatives.
Positive-command confidence ranged from 0.643033 to 0.991629; actual per-trial values
are preserved in the CSV. No confidence scores were injected for these trials.

## Stimuli and limitations

The synthesis voices were Microsoft David Desktop (rates -2, 0, +2) and Microsoft
Zira Desktop (rates -1, +1). Each command had five synthetic variants; this is a
small regression set, not 35 independent speakers or evidence of general human
recognition accuracy. The unrelated-phrase set is also small and does not establish
a general false-activation rate in ambient speech or noise.

The application used its real file-input recognizer, fixed grammar, confidence
gate and existing simulation dispatcher. Simulation was local in-process without
camera streaming. These results must not be pooled with the remote-TCP/camera
manual trials or described as a microphone evaluation.

recognition_elapsed_ms includes process startup and recognition from a WAV file.
dispatch_to_gui_ms ends at movement-state change for continuous movement, but at
completion for posture/Stop. These endpoints differ and must not be treated as
one uniform latency metric. None is a measurement of physical robot latency.

The real low-confidence values in this run were not forced; deterministic mocked
result tests separately verify rejection below 0.60 and acceptance at the boundary.
The 35 human spoken-command trials remain pending.

## Preserved blocked attempts

synthetic-voice-001 was blocked because the Codex execution context could not
access the installed recognizer. synthetic-voice-002 confirmed an available en-US
recognizer but stopped in silence generation at an unsupported [short] alias.
The writer was corrected to explicit System.Int16 fields and its real WAV header,
duration, and samples passed a focused PowerShell/Python regression check.
Both attempts have zero executed recognition trials and are excluded from all
accuracy/success denominators. Their reports and generated partial stimuli remain
as an audit trail; they are not passing evaluations.

## Evidence

- [Successful summary](synthetic-voice-00/summary.json)
- [All trial outcomes](synthetic-voice-00/trials.csv)
- [Stimulus manifest](synthetic-voice-00/manifest.json)
- [Source hashes and verification](synthetic-voice-00/provenance.json)
- [Application console](synthetic-voice-00/console.log)
- [Blocked execution-context attempt](synthetic-voice-001/summary.json)
- [Blocked WAV-generation attempt](synthetic-voice-002/summary.json)

## Checkpoint regression verification

The final Windows suite passed all 195 tests after the explicit PCM integer-type
fix, WAV format regression, file-input recognizer changes, and camera lifecycle
regression. The recorded 35 manual and 41 synthetic-audio evaluation rows are
separate evidence and are not counted as unittest test cases.
