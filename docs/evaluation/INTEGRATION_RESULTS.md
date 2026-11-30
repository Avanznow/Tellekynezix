# Remote simulation and synthetic camera integration result

## Evidence and scope

Evidence: operator-supplied GUI screenshots and console transcript from this chat.
The transcript spans 8:37:53 PM to 8:41:22 PM; the capture date and UTC offset were
not supplied. This is a preliminary integration observation, not a controlled
performance study. No physical NAO robot was connected.

Configuration observed/reported:

- Windows Avatar GUI, Remote simulation at 127.0.0.1:8765.
- Pop!_OS VM simulation and synthetic camera servers in separate terminals.
- Camera endpoint 127.0.0.1:8766 via VirtualBox NAT forwarding.
- Synthetic RGB preview: 320x240; screenshots show approximately 4.7-4.8 delivered
  frames/s. These are momentary/GUI summary readings, not a measured session mean.
- Voice vocabulary: seven commands; configured recognition threshold 0.60.

## Observed results

| Area | Evidence | Result and limits |
|---|---|---|
| Manual movement | Forward, right turn, left turn, backward, then Stop logged | All four requested directions started; switching and Stop reported completion in simulation |
| Postures | Sit at 8:39:41, complete 8:39:43; Stand at 8:39:45, complete 8:39:47 | Both reported verified simulated completion; coarse timestamps do not establish precise response time |
| Voice | Seven recognized phrases followed by corresponding simulation actions | Each supported phrase was exercised once successfully; repetition and balanced trials remain |
| Missed speech | No command recognized at 8:40:13, 8:40:27, 8:40:47 | Three unsuccessful recognition attempts; intended phrases and audio conditions unknown |
| Independent camera | Final screenshot shows simulation disconnected and preview running at about 4.8 frames/s | Camera remained available independently of simulation connection |
| Telemetry cleanup | Final screenshot shows battery/distance unavailable and posture Unknown | Expected disconnected state; no claim that fixed simulated sensors measure the scene |
| Capture and restart | Earlier screenshots show Frame saved, preview stopped, and preview starting | Preliminary operator workflow verified; latest combined transcript contains no capture event |
| Camera interruption | Earlier console screenshot shows remote host closed connection, followed by a later explicit preview start | Operator reported successful interruption/restart check; exact recovery timing was not measured |

The supplied voice segment contains 10 logged recognition outcomes: seven accepted
phrases and three no-recognition events. This is a descriptive count, not a claim
of 70% recognition accuracy: intended speech for unsuccessful attempts, trial
protocol, and a complete independent attempt count were not recorded.

The screenshots and transcript do not prove frame continuity throughout every
command, absence of brief freezes, measured end-to-end latency, or hardware safety.
They also do not establish physical NAO movement or onboard camera operation.

## Automated checkpoint evidence

At camera commit ad86176, the Windows suite completed 190 tests successfully.
That includes mock SDK tests and localhost transport/Qt checks. Separately, the
operator supplied a Pop!_OS result showing all 20 hardware-motion mock tests passed.
Mocked SDK results do not substitute for physical robot validation.

## Follow-up

Use [the evaluation protocol](README.md) and a fresh copy of
[the blank trial template](trials_template.csv) for controlled repeated trials.
Do not replace missing measurements with estimates from rounded console times.
