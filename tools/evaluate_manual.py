"""Automated GUI-command trials against isolated localhost simulation/camera servers.

No physical robot, microphone, webcam, or external service is used.
"""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QMetaObject, QUrl
from PySide6.QtQuick import QQuickView
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import PySide6
from robot_services.camera_stream import camera_server
from robot_services.qt_simulation import SimulationController
from robot_services.simulation_rpc import simulation_server

COMMANDS = ("forward", "backward", "turn_left", "turn_right", "stop", "Sit", "Stand")
LABELS = dict(forward="walk forward", backward="walk backward", turn_left="turn left",
              turn_right="turn right", stop="stop", Sit="sit down", Stand="stand up")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--soak-seconds", type=float, default=300)
    parser.add_argument("--seed", type=int, default=80)
    args = parser.parse_args(argv)
    if not 1 <= args.repetitions <= 100 or not math.isfinite(args.soak_seconds) or not 0 <= args.soak_seconds <= 3600:
        parser.error("repetitions must be 1..100; soak-seconds must be finite and 0..3600")
    args.output.mkdir(parents=True, exist_ok=False)
    session_id = args.output.name
    app = QApplication.instance() or QApplication([])
    controller = SimulationController()
    camera = controller.cameraPreview
    view = QQuickView()
    view.setResizeMode(QQuickView.SizeRootObjectToView)
    view.resize(1200, 760)
    repo = Path(__file__).resolve().parents[1]
    view.rootContext().setContextProperty("naoSimulation", controller)
    started = time.perf_counter()
    results, scenarios, frame_gaps, fps_samples = [], [], [], []
    last_seq, last_frame_time, gap_open = -1, None, False
    camera_started = None
    motion_context = video_context = None
    logs = (args.output/"console.log").open("w", encoding="utf-8")
    def log(message):
        logs.write(f"{time.perf_counter()-started:.6f}s {message}\n");logs.flush()
    controller.logMessage.connect(log)
    def observe():
        nonlocal last_seq, last_frame_time, gap_open
        now = time.perf_counter()
        if camera.active and camera.hasFrame:
            seq = camera._remote_sequence
            if seq != last_seq:
                if last_frame_time is not None:
                    frame_gaps.append(now-last_frame_time)
                last_seq, last_frame_time, gap_open = seq, now, False
            elif last_frame_time is not None and now-last_frame_time>1 and not gap_open:
                log("Camera observation: no new frame for >1s")
                gap_open = True
        else:
            last_seq, last_frame_time, gap_open = -1, None, False
    def pump(seconds):
        end = time.perf_counter()+seconds
        while time.perf_counter()<end:
            app.processEvents();observe();QTest.qWait(5)
    def wait(predicate, timeout=8):
        end = time.perf_counter()+timeout
        while time.perf_counter()<end:
            app.processEvents();observe()
            if predicate(): return
            QTest.qWait(5)
        raise TimeoutError("Expected GUI state not observed")
    def visual_find(item, name):
        if item.objectName()==name:return item
        for child in item.childItems():
            found=visual_find(child,name)
            if found is not None:return found
    def click(name):
        button=visual_find(view.rootObject(),name)
        if button is None or not button.property("enabled"):
            raise RuntimeError("GUI control unavailable: "+name)
        if not QMetaObject.invokeMethod(button,"clicked"):
            raise RuntimeError("Cannot invoke GUI control: "+name)
    def idle():
        if controller.busy:
            click("simulationStopButton")
            wait(lambda:not controller.busy and not controller.stopping)
    def posture(name):
        idle()
        if controller.posture!=name:
            click("simulationStandButton" if name=="Stand" else "simulationSitButton")
            wait(lambda:controller.posture==name and not controller.busy)
    def on_loop(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine,controller._loop).result(8)
    def trial(command, number, writer, file):
        row = {key:"" for key in writer.fieldnames}
        row.update(session_id=session_id,trial_id=f"M{number:03}",condition="automated_windows_localhost_camera_on",
                   input_method="manual_automated",intended_command=LABELS[command],
                   recognition_result="not_applicable",timing_method="instrumented_gui_observation",
                   evidence_file="console.log")
        try:
            posture("Sit" if command=="Stand" else "Stand")
            row["precondition"]="idle Sit" if command=="Stand" else "idle Stand"
            if command=="stop":
                click("simulationMotion_forward");wait(lambda:controller.motion["action"]=="forward")
                pump(1);row["precondition"]="forward movement for 1s"
            before=dict(controller.motion)
            button=("simulationMotion_"+command if command in COMMANDS[:4] else
                    "simulationStopButton" if command=="stop" else
                    "simulationSitButton" if command=="Sit" else "simulationStandButton")
            t0=time.perf_counter();click(button)
            if command in COMMANDS[:4]:
                wait(lambda:controller.motion["action"]==command and
                     any(abs(controller.motion[k]-before[k])>1e-7 for k in ("x","z","heading")))
                row["response_ms"]=round((time.perf_counter()-t0)*1000,3)
                now=controller.motion
                if command.startswith("turn_"):
                    expected=-1 if command=="turn_left" else 1
                    assert (now["heading"]-before["heading"])*expected>0
                else:
                    angle=math.radians(before["heading"])
                    travel=(now["x"]-before["x"])*math.sin(angle)+(now["z"]-before["z"])*math.cos(angle)
                    assert travel*(1 if command=="forward" else -1)>0
                pump(.15)
            elif command=="stop":
                wait(lambda:controller.motion["action"] in ("settling","idle") and not controller.pending)
                row["response_ms"]=round((time.perf_counter()-t0)*1000,3)
                wait(lambda:not controller.busy and not controller.stopping and controller.posture=="Stand")
                row["completion_ms"]=round((time.perf_counter()-t0)*1000,3)
                position=tuple(controller.motion[k] for k in ("x","z","heading"))
                pump(.2)
                assert position==tuple(controller.motion[k] for k in ("x","z","heading"))
            else:
                wait(lambda:abs(controller.motion["sit_amount"]-before["sit_amount"])>1e-5)
                row["response_ms"]=round((time.perf_counter()-t0)*1000,3)
                wait(lambda:controller.posture==command and not controller.busy)
                row["completion_ms"]=round((time.perf_counter()-t0)*1000,3)
            assert camera.active and camera.hasFrame
            row["action_result"]="correct"
            row["displayed_fps"]=round(camera._fps,3)
            row["notes"]="Programmatic QML button activation; GUI-observed state timing, not physical latency."
        except Exception as exc:
            row["action_result"]="blocked" if isinstance(exc,RuntimeError) else "no_action"
            row["notes"]=f"{type(exc).__name__}: {exc}"
        writer.writerow(row);file.flush();results.append(row)
        print(f"Trial {number}/{7*args.repetitions}: {LABELS[command]} -> {row['action_result']}",flush=True)
    def scenario(name, operation):
        try:operation();outcome="pass";error=""
        except Exception as exc:outcome="fail";error=str(exc)
        scenarios.append(dict(name=name,outcome=outcome,error=error))
        print(f"Scenario {name}: {outcome}",flush=True)
        return outcome == "pass"
    fatal=None
    continuous_seconds=0
    try:
        motion_context=simulation_server(port=0)
        motion_server=on_loop(motion_context.__aenter__())
        video_context=camera_server(port=0,fps=5)
        video_server=on_loop(video_context.__aenter__())
        controller.configureSimulation(True,"127.0.0.1",motion_server.sockets[0].getsockname()[1])
        view.setSource(QUrl.fromLocalFile(str(repo/"ManualNaoControl.qml")))
        if view.status()!=QQuickView.Ready:raise RuntimeError(str(view.errors()))
        view.show();pump(.1)
        visual_find(view.rootObject(), "simulationBackendSelector").setProperty("currentIndex", 1)
        visual_find(view.rootObject(), "simulationRemoteHost").setProperty("text", "127.0.0.1")
        visual_find(view.rootObject(), "simulationRemotePort").setProperty("text", str(motion_server.sockets[0].getsockname()[1]))
        camera.chooseSource("remote");camera.configureRemote("127.0.0.1",video_server.sockets[0].getsockname()[1])
        camera.start();wait(lambda:camera.hasFrame)
        camera_started=time.perf_counter()
        click("simulationConnectButton");wait(lambda:controller.connected and bool(controller.telemetry))
        if not controller.remoteSimulation:
            raise RuntimeError("Evaluation requires confirmed Remote simulation mode")
        commands=list(COMMANDS)*args.repetitions;random.Random(args.seed).shuffle(commands)
        fields=next(csv.reader((repo/"docs/evaluation/trials_template.csv").open(encoding="utf-8")))
        with (args.output/"trials.csv").open("w",newline="",encoding="utf-8") as file:
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
            for number,command in enumerate(commands,1):trial(command,number,writer,file)
        idle()
        while time.perf_counter()-camera_started<args.soak_seconds:
            pump(min(20,args.soak_seconds-(time.perf_counter()-camera_started)))
            fps_samples.append(dict(elapsed_s=round(time.perf_counter()-camera_started,3),fps=round(camera._fps,3)))
            print(f"Camera observation: {time.perf_counter()-camera_started:.0f}s, {camera._fps:.2f} frames/s",flush=True)
            if not camera.active or not camera.hasFrame:raise RuntimeError("Camera stopped during observation")
        continuous_seconds=time.perf_counter()-camera_started
        def capture():
            posture("Stand");click("simulationMotion_forward");wait(lambda:controller.motion["action"]=="forward")
            assert camera.capture(QUrl.fromLocalFile(str((args.output/"moving-capture.png").resolve())))
            idle()
        scenario("capture during movement",capture)
        def reconnect():
            for _ in range(5):
                camera.stop();assert not camera.hasFrame;pump(.3)
                camera.start();wait(lambda:camera.hasFrame)
        if not scenario("five camera stop/restarts",reconnect):
            raise RuntimeError("Camera restart failed; dependent checks not performed")
        def disconnect_independence():
            click("simulationConnectButton");wait(lambda:not controller.connected and not controller.pending)
            seq=camera._remote_sequence;pump(.5)
            assert camera.active and camera._remote_sequence>seq and not controller.telemetry
            click("simulationConnectButton");wait(lambda:controller.connected and bool(controller.telemetry))
        if not scenario("simulation disconnect leaves camera active",disconnect_independence):
            raise RuntimeError("Connection independence check failed; dependent checks not performed")
        on_loop(video_context.__aexit__(None,None,None));video_context=None
        wait(lambda:not camera.active)
        assert not camera.hasFrame
        scenarios.append(dict(name="camera server loss clears preview",outcome="pass",error=""))
        posture("Sit");posture("Stand")
        scenarios.append(dict(name="simulation remains usable after camera loss",outcome="pass",error=""))
        video_context=camera_server(port=0,fps=5);video_server=on_loop(video_context.__aenter__())
        pump(.5);assert not camera.active
        camera.configureRemote("127.0.0.1",video_server.sockets[0].getsockname()[1])
        camera.start();wait(lambda:camera.hasFrame)
        scenarios.append(dict(name="explicit restart after camera server recovery",outcome="pass",error=""))
        on_loop(motion_context.__aexit__(None,None,None));motion_context=None
        wait(lambda:not controller.connected)
        seq=camera._remote_sequence;pump(.5)
        assert camera.active and camera._remote_sequence>seq and not controller.telemetry
        scenarios.append(dict(name="simulation server loss leaves camera active",outcome="pass",error=""))
    except Exception as exc:
        fatal=f"{type(exc).__name__}: {exc}";print("EVALUATION ERROR: "+fatal,flush=True)
        if not continuous_seconds:
            continuous_seconds=(time.perf_counter()-camera_started) if camera_started else 0
    finally:
        camera.stop();view.close();view.setSource(QUrl());app.processEvents()
        if controller.connected:
            controller.disconnectSimulation()
            try:wait(lambda:not controller.connected and not controller.pending)
            except Exception as exc:log("Cleanup: "+str(exc))
        for context in (video_context,motion_context):
            if context:
                try:on_loop(context.__aexit__(None,None,None))
                except Exception as exc:log("Cleanup: "+str(exc))
        controller.close();logs.close()
        counts={LABELS[c]:sum(r["intended_command"]==LABELS[c] and r["action_result"]=="correct" for r in results) for c in COMMANDS}
        report=dict(session_id=session_id,recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            condition="automated_windows_localhost_camera_on",execution="offscreen programmatic QML button activation",
            physical_robot=False,voice_recognition_tested=False,pop_os_network_tested=False,
            python=platform.python_version(),platform=platform.platform(),qt=PySide6.__version__,seed=args.seed,
            commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
            runner_uncommitted=True,simulation_backend="remote_tcp" if controller.remoteSimulation else "local_in_process",
            trial_count=len(results),planned_trial_count=7*args.repetitions,
            correct_by_command=counts,scenarios=scenarios,fatal_error=fatal,
            continuous_camera_observation_s=round(continuous_seconds,3),
            maximum_observed_frame_gap_ms=round(max(frame_gaps,default=0)*1000,3),
            observed_frame_gaps_over_1s=sum(gap>1 for gap in frame_gaps),fps_samples=fps_samples,
            timing_limitations="perf_counter to GUI-observed state; polling/Qt scheduling and serialized simulation RPC included; not physical or network-only latency")
        (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return 1 if fatal or len(results)!=7*args.repetitions or any(r["action_result"]!="correct" for r in results) or any(s["outcome"]!="pass" for s in scenarios) else 0


if __name__=="__main__":
    raise SystemExit(main())
