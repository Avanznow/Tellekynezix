"""Staged, supervised hardware checks; inspection is default, no command sequences."""
import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time

from .camera_stream import QiCameraSource
from .models import PostureOutcome
from .qi_motion import QiMotionService
from .qi_service import QiRobotService


@dataclass(frozen=True)
class ValidationOptions:
    host: str
    stage: str = "inspect"
    port: int = 9559
    timeout: float = 5
    confirm_host: str | None = None
    supervised: bool = False
    command: str | None = None
    posture: str | None = None
    speed: float = .25
    duration: float = .5
    camera: int = 0
    frames: int = 3

    def __post_init__(self):
        QiRobotService(self.host,self.port,self.timeout)  # Validation, no SDK/network.
        if self.stage not in ("inspect","camera","posture","move","stop"):
            raise ValueError("Unknown validation stage")
        if self.stage != "inspect" and (self.confirm_host != self.host or self.supervised is not True):
            raise ValueError("Selected stage requires --supervised and --confirm-host matching --host")
        if self.stage == "move" and self.command not in QiMotionService.COMMANDS:
            raise ValueError("Movement stage requires one supported --command")
        if self.stage == "posture" and self.posture not in ("Stand","Sit"):
            raise ValueError("Posture stage requires --posture Stand or Sit")
        for name, value, minimum, maximum in (("speed",self.speed,0,.5),("duration",self.duration,0,1)):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not minimum<value<=maximum:
                raise ValueError(f"{name} must be finite and in ({minimum}, {maximum}]")
        if type(self.frames) is not int or not 1<=self.frames<=5 or type(self.camera) is not int or self.camera not in (0,1):
            raise ValueError("frames must be 1..5 and camera must be 0 or 1")
        if self.command is not None and self.stage != "move":
            raise ValueError("--command applies only to move stage")
        if self.posture is not None and self.stage != "posture":
            raise ValueError("--posture applies only to posture stage")


def make_service(options):
    if options.stage == "camera":
        return QiCameraSource(options.host,options.port,options.timeout,camera=options.camera)
    if options.stage in ("move","stop"):
        return QiMotionService(options.host,options.port,options.timeout,enable_motion=True)
    return QiRobotService(options.host,options.port,options.timeout,enable_posture=options.stage=="posture")


async def validate_stage(options, folder, *, service_factory=make_service, sleep=asyncio.sleep):
    """Write results even on error/cancellation; never retry an actuation request."""
    report=dict(schema_version=1,stage=options.stage,host=options.host,port=options.port,
        started_at_utc=datetime.now(timezone.utc).isoformat(),status="running",
        operator_confirmation=options.stage!="inspect",platform=platform.platform(),
        python=platform.python_version(),parameters=asdict(options),events=[],data={},
        physical_safety_verified=False,movement_or_posture_retries=False,
        cleanup_stop_may_be_attempted=options.stage in ("move","stop"))
    started=time.monotonic()
    def event(name, outcome, detail=""):
        report["events"].append(dict(elapsed_s=round(time.monotonic()-started,6),event=name,outcome=outcome,detail=detail))
    def save():
        (folder/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    service=None
    cancelled=False
    save()
    try:
        service=service_factory(options)
        if options.stage=="camera":
            await service.open();event("camera_subscription","PASS")
            frames=[]
            for index in range(options.frames):
                frame=await service.frame()
                frames.append(dict(**frame.header(),sha256=hashlib.sha256(frame.data).hexdigest()))
                if index+1<options.frames:await sleep(.2)
            report["data"]["frames"]=frames
            repeated=sum(a["acquired_at"]==b["acquired_at"] for a,b in zip(frames,frames[1:]))
            event("frame_contract","PASS",f"{len(frames)} RGB frames validated; pixel data not saved")
            if repeated:event("acquisition_timestamp","WARNING",f"{repeated} repeated timestamps; freshness not established")
        else:
            status=await service.connect()
            if not status.connected:raise RuntimeError("SDK did not confirm connection")
            event("connection","PASS")
            if options.stage=="inspect":
                identity=await service.inspect_identity()
                report["data"]["identity"]=identity
                for name,field in identity.items():
                    event(name,"PASS" if field["value"] is not None else "WARNING",field["error"] or "Read from ALSystem")
                report["data"]["robot_model"]={"value":None,"status":"NOT TESTED","detail":"Record model from lab identification; not inferred from robot name"}
                services=await service.inspect_services();report["data"]["services"]=services
                for name,present in services.items():
                    event(name,"PASS" if present else "FAIL" if name in ("ALBattery","ALMemory") else "WARNING")
                snapshot=await service.read_telemetry();report["data"]["telemetry"]=snapshot.to_dict()
                for name in ("battery","imu","ultrasonic","fsr","joints"):
                    sample=getattr(snapshot,name)
                    event(name,"PASS" if sample.quality.value=="valid" else "FAIL" if sample.quality.value=="invalid" else "WARNING",sample.error or sample.quality.value)
                if not (await service.get_status()).connected:raise RuntimeError("Connection lost during inspection")
            elif options.stage=="posture":
                result=await service.set_posture(options.posture,options.speed)
                report["data"]["posture"]=asdict(result)
                event("posture_result","PASS" if result.outcome==PostureOutcome.COMPLETED_VERIFIED else "FAIL",result.message or result.outcome.value)
            elif options.stage=="move":
                # Timer is client-side after acknowledgement, not a robot watchdog.
                report["data"]["accepted"]=asdict(await service.start_motion(options.command,options.speed))
                event("movement_request","PASS","Accepted; physical travel not measured")
                await sleep(options.duration)
                stopped=await service.stop_motion();report["data"]["stop"]=asdict(stopped)
                if stopped.active is not False or stopped.uncertain:raise RuntimeError("Walking stop was not verified")
                event("walking_stop","PASS","SDK reports inactive; no automatic Stand request")
            else:
                stopped=await service.stop_motion();report["data"]["stop"]=asdict(stopped)
                if stopped.active is not False or stopped.uncertain:raise RuntimeError("Walking stop was not verified")
                event("walking_stop","PASS")
        report["status"]="completed"
    except asyncio.CancelledError:
        cancelled=True;report["status"]="cancelled";event("stage","FAIL","Cancelled; physical completion may be unknown")
    except Exception as exc:
        report["status"]="failed";event("stage","FAIL",f"{type(exc).__name__}: {exc}")
    finally:
        if service is not None:
            try:
                await (service.close() if options.stage=="camera" else service.disconnect())
                event("cleanup","PASS","Adapter cleanup completed; movement cleanup may issue another Stop; no independent proof of physical safety")
            except (Exception,asyncio.CancelledError) as exc:
                if isinstance(exc,asyncio.CancelledError):cancelled=True
                report["status"]="failed";event("cleanup","FAIL",str(exc))
            if options.stage in ("move","stop"):
                report["data"]["last_motion_state"]=asdict(service.last_motion_state)
        report["ended_at_utc"]=datetime.now(timezone.utc).isoformat()
        report["elapsed_s"]=round(time.monotonic()-started,6)
        if any(e["outcome"]=="FAIL" for e in report["events"]):report["status"]="cancelled" if cancelled else "failed"
        # SDK activity timestamps are datetime objects; encode them explicitly.
        report=json.loads(json.dumps(report,default=lambda value:value.isoformat(),allow_nan=False))
        save()
    if cancelled:raise asyncio.CancelledError
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",required=True)
    parser.add_argument("--port",type=int,default=9559)
    parser.add_argument("--stage",choices=("inspect","camera","posture","move","stop"),default="inspect")
    parser.add_argument("--output",type=Path,required=True,help="New report directory")
    parser.add_argument("--confirm-host")
    parser.add_argument("--supervised",action="store_true")
    parser.add_argument("--command",choices=QiMotionService.COMMANDS)
    parser.add_argument("--posture",choices=("Stand","Sit"))
    parser.add_argument("--duration",type=float,default=.5)
    parser.add_argument("--speed",type=float,default=.25)
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--frames",type=int,default=3)
    parser.add_argument("--timeout",type=float,default=5)
    args=parser.parse_args(argv)
    values=vars(args).copy();folder=values.pop("output")
    try:
        options=ValidationOptions(**values)
        folder.mkdir(parents=True,exist_ok=False)
    except (ValueError,OSError) as exc:parser.error(str(exc))
    try:
        report=asyncio.run(validate_stage(options,folder))
    except KeyboardInterrupt:
        print(f"Cancelled. Review {folder}/report.json; verify the robot locally.")
        return 130
    print(f"Stage {options.stage}: {report['status']}. Report: {folder}/report.json")
    print("SDK results do not certify physical safety. No automatic retries.")
    return 1 if report["status"]!="completed" else 0


if __name__=="__main__":raise SystemExit(main())
