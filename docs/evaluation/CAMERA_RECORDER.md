# GUI camera-delivery evaluation recorder

The camera panel can record a five-minute statistics session while the Windows
GUI receives remote frames from Pop!_OS. It records no video, image pixels, audio,
or microphone input. Capture still saves an image only when explicitly requested.
This tool measures valid frame delivery to the GUI video sink, not actual screen
presentation or camera-to-screen latency.

## Run on the actual VM connection

1. Start the Pop!_OS synthetic camera server on 8766 and the remote simulation
   server on 8765 in separate terminals, as described in REMOTE_CAMERA.md.
2. Open GUI5.py on Windows. Select Remote NAO camera, connect to the forwarded
   camera endpoint and wait for a live preview labeled Synthetic test frames.
3. Click **Evaluate 5 min**. Recording begins at that click after frames exist;
   preview startup time before the click is not measured.
4. Exercise remote simulation commands during the five-minute session. The
   recorder does not issue commands automatically or establish which movement
   commands were exercised. Save the console log separately for that evidence.
5. Leave streaming running for a continuous-delivery trial. For a separate
   recovery trial, Stop/restart, Capture, or interrupt the server as needed.
   The statistics session continues through these interruptions until its deadline.
6. At 300 seconds it ends automatically, leaving preview running. **End** ends
   early and the report records manual termination and actual observed duration.
7. Click **Export**, choose an existing local folder, and retain both exported
   files. A uniquely named camera-evaluation subfolder prevents overwriting.
   Export the report before starting another session or closing the application.

The completed report is held in memory until export. Closing the application
before export loses that in-memory report. Leaving the camera view stops preview
but does not stop the five-minute statistics timer. If the GUI event loop is
blocked, the session is finalized when control resumes and capped at its planned
monotonic deadline; event detection cannot resolve activity hidden during a block.

## Exported files

- summary.json: source/endpoint and environment metadata, start/end UTC,
  planned/observed duration, frame counts, dimensions, average delivery rates,
  active gaps, inactive time, errors, Stop/start events and captures.
- events.csv: one-second samples and source/format changes, gap boundaries,
  preview starts/stops/errors, capture events, and session completion.

An active delivery gap is a no-new-frame interval **greater than one second**
while preview is active. A gap is counted once, including when no later frame
arrives. A Qt timer checks at 250 ms intervals; detection/event reporting is
subject to GUI scheduling. Stop closes the active interval and begins separately
counted preview-inactive time. Restart begins a new active interval, including
its wait for the first frame. A stream failure records an error and subsequent
inactive time rather than silently disappearing from the report.

Overall delivery FPS uses total observed time, including explicit stops. Active
preview delivery FPS excludes preview-inactive time but includes active stalls
and restart waits. Maximum active no-frame interval includes the final partial
interval at session end and is not network latency or a physical camera freeze
measurement. Multiple sources/dimensions in one session are flagged, so mixed
synthetic/physical/local results must not be presented as one controlled source.

Events are capped at 10,000 rows. If exceeded, events_dropped is nonzero and the
event log is incomplete, even though aggregate counters continue. An export
failure retains the in-memory report for retry and does not start a new session.
A partial failed-export subfolder may remain; a retry creates a different folder.

## Evaluation context

The endpoint and synthetic/NAO source label come from the received stream.
127.0.0.1 can mean a local server or a VirtualBox forwarded VM, so the report
cannot prove network topology automatically. Record the Pop!_OS host, VirtualBox
forwarding setup, server commit/configuration, camera rate/resolution request,
commands exercised and any intentional interruptions alongside the exports.
No physical compatibility or general human usability is certified by a recording.
The 35 microphone trials remain deferred and are not represented by this tool.

## Checks

```powershell
python -B -m unittest discover -s tests -p test_camera_evaluation.py -v
python -B -m unittest discover -s tests -p test_qt_remote_camera.py -v
```

Deterministic clock tests cover duration, gaps/tail stalls, intentional stops,
source changes, bounded event storage, export failures and unique output folders.
A Qt/localhost synthetic-stream test verifies live recording, Capture, Stop/restart
and export. These tests do not substitute for the five-minute VM session.
