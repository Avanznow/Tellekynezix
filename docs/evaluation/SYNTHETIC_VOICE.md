# Synthetic-audio speech evaluation

This evaluates real Windows System.Speech recognition of generated WAV files,
using the production grammar, 0.60 confidence threshold, session guards and
simulation command dispatcher. It does not open a microphone or speaker output.
These are synthetic-audio software trials, not human recognition-accuracy or
usability trials. No physical robot or external service is contacted.

## Run from normal Windows PowerShell

The Codex execution environment previously could not enumerate the installed
recognizer/voices, while the operator's regular PowerShell and GUI could recognize
speech. That context difference is not evidence that the computer needs speech
components reinstalled. If the runner reports blocked here, run in the same normal
Windows session that passed the recognizer check and manual voice trials.

```powershell
cd "C:\Users\Elias GM\Avatar-Elias-Fork-SE699"
.\.venv\Scripts\python.exe -B tools/evaluate_voice.py --output docs/evaluation/results/synthetic-voice-003
```

Use a NEW output directory for each run; existing results cannot be overwritten.
The first automated attempt is saved as synthetic-voice-001, blocked with zero
executed trials. The next attempt, synthetic-voice-002, confirmed the en-US
recognizer but stopped in the silence generator because `[short]` was unsupported.
That writer now uses explicit System.Int16 fields and has a WAV-format regression
check that does not require speech components. Both blocked runs remain preserved.
Run the command locally after saving these checkpoint files;
Pop!_OS cannot run Windows System.Speech. No separate simulation server is needed.

The runner performs the following steps:

1. Checks the installed recognizer without microphone access.
2. Synthesizes five WAVs per command, 35 total. It uses available enabled English
   desktop voices and rates -2, -1, 0, +1, +2. These are synthetic variations,
   not independent human speakers or a sample representative of users.
3. Generates five unrelated phrases and one two-second PCM silence WAV.
4. Shuffles the 41 inputs with seed 80, prepares simulated posture/motion outside
   each scored trial, and starts the production recognizer with explicit WaveFile
   input. The ordinary Speak Command button still uses the microphone as before.
5. Records exact recognition/confidence and checks the resulting simulation action.
   Silence and unrelated speech are checked for acoustic false acceptance and
   unintended action, even when a recognized command is blocked by current state.
6. Saves manifest.json, trials.csv, console.log, summary.json and generated WAVs.
   The audio files contain synthesized phrases/silence only, never recorded speech.

Do not run additional microphone recognition simultaneously. Take the results as
measured: constrained grammar can classify unrelated speech as a known command.
False acceptances are reported as failures, not silently removed or retried.

## Outcomes and timing

- Exit 0: all 35 intended actions correct and six negatives have no false accept or
  evaluation error.
- Exit 1: completed/incomplete run with a failed command, false acceptance or error.
- Exit 2: blocked preflight (unavailable recognizer/voice/runtime); zero scored
  recognition trials. Blocked status is neither a pass nor zero-percent accuracy.
- A recognition result is correct only when it exactly matches the intended phrase
  and meets the same production threshold. No-recognition and low-confidence
  attempts remain in the denominator for an executed synthetic command session.
- recognition_elapsed_ms starts before recognizer-process launch and ends when the
  parsed recognition result reaches Python. It includes startup and file recognition,
  not a human utterance-end-to-action delay.
- dispatch_to_gui_ms runs from command dispatch to a matching movement-state change
  or posture/Stop completion. Continuous starts and finite operations therefore
  use different endpoints; compare them only with that distinction stated.
- A repeated synthesized phrase is not a new independent speaker. Report voice
  identity, rate, WAV hashes and sample counts with any synthetic success rate.

## Low-confidence handling and scope

The runner records the recognizer's actual confidence. It does not fabricate
low-confidence recognizer outputs or force confidence values to make trials pass.
The <0.60 rejection rule and exact boundary are covered by deterministic unit tests
in test_voice_commands.py. Those mocked-result tests must remain separate from
real synthetic-audio recognition statistics.

This runner exercises an in-process local simulation controller with no camera
preview, not the earlier remote-TCP/camera evaluation condition. Microphone noise,
pronunciation, accents, acoustic feedback, actual camera continuity, and human
usability still require separately recorded trials.

## API references

- [Recognition from WAV](https://learn.microsoft.com/en-us/dotnet/api/system.speech.recognition.speechrecognitionengine.setinputtowavefile)
- [Synthesis to WAV](https://learn.microsoft.com/en-us/dotnet/api/system.speech.synthesis.speechsynthesizer.setoutputtowavefile)

## Recorded result

The operator completed a successful normal-PowerShell run in synthetic-voice-00.
See [the reviewed results](results/SYNTHETIC_VOICE_RESULTS.md). The example command
above uses a new directory deliberately; existing evidence must not be overwritten.
