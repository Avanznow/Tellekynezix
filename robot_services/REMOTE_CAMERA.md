# Remote camera preview

Camera streaming uses a separate TCP connection from movement and telemetry.
The default source is synthetic and never imports `qi` or activates a camera.
The opt-in NAO source owns a dedicated SDK session and ALVideoDevice subscription.
Physical NAO formats, firmware compatibility, image orientation, performance,
and cleanup still require robot validation. No audio is captured.

## Synthetic Pop!_OS-to-Windows trial

After committing/pushing and pulling this checkpoint on Pop!_OS:

```bash
cd ~/Avatar-Elias-Fork-SE699
source ~/nao-qi-test/bin/activate
python -B -m robot_services.camera_stream --host 0.0.0.0 --source synthetic
```

Keep this terminal open. With VirtualBox NAT, add a separate TCP port-forward
rule: host address 127.0.0.1, host port 8766, guest port 8766, guest IP blank
unless the VM configuration requires a specific guest address. Keep the existing
simulation rule on 8765. On a trusted direct network use the VM's reachable IP.
The service has no authentication or encryption: bind to loopback by default and
use only the controlled lab/host-to-VM network for this prototype.

Start the Windows GUI and select Remote NAO camera in Camera View. Set host
127.0.0.1 and port 8766 when using that NAT rule. Click Start Stream. The preview
should show changing color bands and the source label must say Synthetic test
frames. This validates transport and display, not NAO camera operation.

Check Stop Stream clears the picture, restart, PNG capture, source switching,
and stopping the server while previewing. Loss must clear the preview and show
an error; restarting the service alone must not silently reconnect the GUI.
Simulation movement and camera preview can run independently in separate terminals.

## Later physical source (explicit opt-in)

Only after the [first-connection checks](READINESS.md), replace ROBOT_IP:

```bash
python -B -m robot_services.camera_stream --source nao --robot-host ROBOT_IP --camera 0 --host 127.0.0.1
```

Use an appropriate trusted listen address/port-forward for Windows access.
`--camera 0` requests the top camera and `--camera 1` the bottom camera.
The robot SDK port defaults to 9559 (`--robot-port` changes it). The camera
service listens on 8766 (`--port` changes it). GUI host/port refer to the camera
service, not the robot's SDK endpoint. `--fps` accepts 1..15, default 5.
Initial requested resolution is QVGA (320x240), RGB color space 11.

Subscription starts only after the connected viewer requests its first frame.
Use the returned SDK subscription handle, not the requested name, for subsequent
calls. Each retrieved image is copied/validated and releaseImage is attempted;
Stop/EOF/server shutdown attempts unsubscribe and session disconnect. Normal
unsubscribe failures are logged, and session closure is still attempted.
Timed-out native subscriptions may have unknown remote completion/handles;
local socket closure cannot guarantee remote cleanup. Report and inspect such
failures on the robot before retrying. No automatic subscription retries occur.

## Frame contract and bounded buffering

A client sends exactly `FRAME` plus newline for each requested image. The server
returns a four-byte unsigned big-endian JSON-header length, then that UTF-8 header,
then the raw RGB payload. Version 1 header fields are:

- width and height, bounded to 640x480;
- format: RGB8, tightly packed rows, three bytes per pixel;
- size: exactly width * height * 3;
- sequence: increasing nonnegative integer for that stream;
- acquired_at: UTC ISO timestamp (NAO SDK acquisition clock for physical frames);
- source: synthetic, nao-camera-0, or nao-camera-1;
- version: 1.

Headers are at most 2,048 bytes; raw pixels at most 921,600 bytes. Invalid fields,
truncated packets, oversized packets, or repeated GUI sequences terminate preview.
The SDK image container must have dimensions, three layers, RGB color space,
seconds/microseconds timestamp and binary pixel data. Legacy string payloads
are rejected rather than guessed; validate the actual libqi representation later.

There is no unbounded frame queue: the viewer requests its next frame only after
processing the previous frame; the server enforces its rate limit and supports
one viewer at a time. Acquisition uses getImageRemote, requesting the latest
available image. TCP buffers are bounded in the Qt receiver. A slow viewer reduces
frame rate instead of accumulating a history of frames. Resolution/rate are
prototype defaults, not measured delivery guarantees.

The GUI uses asynchronous Qt sockets and never blocks the GUI thread waiting for
frames. Initial connection/frame timeouts are bounded, with a longer first-frame
allowance for SDK setup; subsequent frame waits time out after seven seconds.
A stale image may remain visible until that timeout, then is cleared. Native SDK
operations have five-second per-call limits; idle requests and blocked socket
writes have timeouts. Displayed frames/s is local delivery rate, not end-to-end
latency. Windows and robot clocks must be compared before calculating latency.

## Automated checks

```bash
python -B -m unittest discover -s tests -p test_camera_stream.py -v
python -B -m unittest discover -s tests -p test_qt_remote_camera.py -v
```

Mocked SDK tests validate subscription options, returned handles, timestamps,
RGB payloads, release and cleanup. Localhost tests cover fragmented transport,
invalid/oversized frames, timeouts, one-viewer limits and shutdown. Qt checks cover
real TCP synthetic frames, PNG capture, Stop/restart, source switching and errors.
These checks do not establish a Windows-to-Pop!_OS round trip; run the manual
synthetic trial above after deploying the checkpoint.

References: [ALVideoDevice API](https://doc.aldebaran.com/2-8/naoqi/vision/alvideodevice-api.html)
and [Python image example](https://doc.aldebaran.com/2-8/dev/python/examples/vision/get_image.html).

## Combined integration observation and evaluation

The operator subsequently reported a successful Pop!_OS-to-Windows synthetic
trial, capture/Stop/restart, server-interruption recovery, and combined remote
simulation/voice operation. The final screenshot shows preview continuing after
simulation disconnect. See [the evidence summary](../docs/evaluation/INTEGRATION_RESULTS.md)
for limits and [the repeatable evaluation protocol](../docs/evaluation/README.md)
for formal trial recording. These observations do not validate physical NAO video.

## GUI delivery recorder

Camera View includes Evaluate 5 min, End and Export controls. See the
[camera-delivery recording procedure](../docs/evaluation/CAMERA_RECORDER.md).
It exports statistics and events only; microphone trials remain deferred and
video/audio recording is not enabled by this recorder.
