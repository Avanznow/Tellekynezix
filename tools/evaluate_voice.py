"""Real Windows recognition of synthetic WAV files; never opens a microphone.

Blocked speech runtimes produce a report with zero executed trials, not passes.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def speech_json(script, args, timeout):
    program=str(Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32/WindowsPowerShell/v1.0/powershell.exe")
    result=subprocess.run([program,"-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass",
                           "-File",str(script),*args],capture_output=True,text=True,timeout=timeout)
    objects=[]
    for line in result.stdout.splitlines():
        try:objects.append(json.loads(line))
        except ValueError:pass
    if result.returncode or not objects or "error" in objects[-1]:
        detail=objects[-1].get("error") if objects and isinstance(objects[-1],dict) else result.stderr.strip()
        raise RuntimeError(detail or "Windows speech process returned no report")
    return objects[-1]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=80)
    args=parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=False)
    summary=dict(session_id=args.output.name,condition="synthetic_audio_local_simulation",
                 microphone_used=False,physical_robot=False,pop_os_network_tested=False,
                 planned_command_trials=35,planned_negative_trials=6,executed_command_trials=0,
                 executed_negative_trials=0,status="blocked",environment=platform.platform(),
                 seed=args.seed,recorded_at_utc=datetime.now(timezone.utc).isoformat())
    summary_path=args.output/"summary.json"
    def save():summary_path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    try:
        if sys.platform!="win32":raise RuntimeError("Windows System.Speech is required")
        summary["recognizer"]=speech_json(REPO/"robot_services/recognize_voice.ps1",["-Check"],15)
        manifest=speech_json(REPO/"tools/synthesize_voice.ps1",["-OutputDirectory",str((args.output/"audio").resolve())],180)
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
        trials=manifest["trials"]
        if len(trials)!=41 or sum(t["category"]=="command" for t in trials)!=35:
            raise ValueError("Expected 35 command WAVs and six negative WAVs")
        random.Random(args.seed).shuffle(trials)
    except (Exception,subprocess.TimeoutExpired) as exc:
        summary["reason"]=str(exc);save()
        print("BLOCKED: "+str(exc),flush=True)
        print("No recognition or action trials executed; no microphone was opened.",flush=True)
        return 2
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from robot_services.qt_simulation import SimulationController
    from robot_services.qt_voice import MIN_CONFIDENCE
    from robot_services.voice_commands import resolve_command
    app=QApplication.instance() or QApplication([])
    controller=SimulationController()
    voice=controller.voice
    raw=[];dispatch=[]
    voice.recognitionObserved.connect(lambda text,confidence:raw.append((text,confidence,time.perf_counter())))
    original=controller.executeVoiceCommand
    def observed_dispatch(phrase):
        t=time.perf_counter();accepted=original(phrase)
        dispatch.append((phrase,accepted,t));return accepted
    controller.executeVoiceCommand=observed_dispatch
    logs=(args.output/"console.log").open("w",encoding="utf-8")
    controller.logMessage.connect(lambda text:(logs.write(text+"\n"),logs.flush()))
    def wait(predicate,timeout=18):
        end=time.perf_counter()+timeout
        while time.perf_counter()<end:
            app.processEvents()
            if predicate():return
            QTest.qWait(5)
        raise TimeoutError("Expected voice/simulation state not observed")
    def pump(seconds):
        end=time.perf_counter()+seconds
        while time.perf_counter()<end:app.processEvents();QTest.qWait(5)
    def idle():
        if controller.busy:
            if controller.motion["action"] in ("forward","backward","turn_left","turn_right"):
                controller.stopMotion()
            wait(lambda:not controller.busy)
    def posture(name):
        idle()
        if controller.posture!=name:
            controller.requestPosture(name);wait(lambda:controller.posture==name and not controller.busy)
    fields=["trial_id","category","intended_phrase","recognized_phrase","confidence","recognition_result",
            "action_result","recognition_elapsed_ms","dispatch_to_gui_ms","synthesis_voice","synthesis_rate",
            "wave_sha256","notes"]
    rows=[]
    fatal=None
    try:
        controller.connectSimulation();wait(lambda:controller.connected and not controller.pending)
        with (args.output/"trials.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for index,trial in enumerate(trials,1):
                raw.clear();dispatch.clear()
                row={key:"" for key in fields}
                row.update(trial_id=f"S{index:03}",category=trial["category"],intended_phrase=trial["intended"],
                           synthesis_voice=trial["voice"],synthesis_rate=trial["rate"],
                           wave_sha256=hashlib.sha256(Path(trial["file"]).read_bytes()).hexdigest())
                try:
                    posture("Sit" if trial["intended"]=="stand up" else "Stand")
                    if trial["category"]=="command" and trial["intended"]=="stop":
                        controller.requestMotion("forward");wait(lambda:controller.motion["action"]=="forward");pump(1)
                    before=dict(controller.motion)
                    started=time.perf_counter()
                    voice.start_wave_test(trial["file"])
                    wait(lambda:not voice.listening)
                    if not raw:
                        raise RuntimeError("Recognizer returned no valid result: "+voice.status)
                    phrase,confidence,observed=raw[-1]
                    row.update(recognized_phrase=phrase,confidence=confidence,
                               recognition_elapsed_ms=round((observed-started)*1000,3))
                    acoustic_accept=bool(phrase) and confidence>=MIN_CONFIDENCE and resolve_command(phrase) is not None
                    if trial["category"]!="command":
                        row["recognition_result"]="false_accept" if acoustic_accept else "rejected"
                        row["action_result"]="false_accept" if any(x[1] for x in dispatch) else "no_action"
                    else:
                        row["recognition_result"]=("no_recognition" if not phrase else "low_confidence" if confidence<MIN_CONFIDENCE
                                                   else "correct" if phrase==trial["intended"] else "wrong")
                        accepted=any(x[1] for x in dispatch)
                        row["action_result"]="wrong" if accepted and phrase!=trial["intended"] else "no_action"
                        if accepted and phrase==trial["intended"]:
                            kind,value=resolve_command(phrase)
                            if kind=="motion":
                                wait(lambda:controller.motion["action"]==value and any(
                                    abs(controller.motion[k]-before[k])>1e-7 for k in ("x","z","heading")))
                            elif kind=="posture":wait(lambda:controller.posture==value and not controller.busy)
                            else:
                                wait(lambda:not controller.busy and controller.posture=="Stand")
                                position=tuple(controller.motion[k] for k in ("x","z","heading"));pump(.2)
                                assert position==tuple(controller.motion[k] for k in ("x","z","heading"))
                            row["dispatch_to_gui_ms"]=round((time.perf_counter()-dispatch[-1][2])*1000,3)
                            row["action_result"]="correct"
                    row["notes"]="Real WAV recognition; synthetic voice, no microphone. Timing includes process/audio-file recognition."
                except Exception as exc:
                    row.update(action_result="error",notes=f"{type(exc).__name__}: {exc}")
                rows.append(row);writer.writerow(row);f.flush()
                print(f"Trial {index}/41: {trial['category']} {trial['intended']!r}: {row['recognition_result']} / {row['action_result']}",flush=True)
    except Exception as exc:fatal=str(exc)
    finally:
        voice.cancel();controller.close();logs.close()
        commands=[r for r in rows if r["category"]=="command"]
        negatives=[r for r in rows if r["category"]!="command"]
        summary.update(status="completed" if fatal is None and len(rows)==41 else "incomplete",fatal_error=fatal,
                       confidence_threshold=MIN_CONFIDENCE,executed_command_trials=len(commands),
                       executed_negative_trials=len(negatives),
                       correct_recognition=sum(r["recognition_result"]=="correct" for r in commands),
                       correct_action=sum(r["action_result"]=="correct" for r in commands),
                       false_accepts=sum(r["recognition_result"]=="false_accept" for r in negatives),
                       negative_errors=sum(r["action_result"]=="error" for r in negatives),
                       low_confidence_gate="Covered by deterministic unit tests; actual WAV confidence is not forced.")
        save()
    return 0 if summary["status"]=="completed" and summary["correct_action"]==35 and not summary["false_accepts"] and not summary["negative_errors"] else 1


if __name__=="__main__":raise SystemExit(main())
