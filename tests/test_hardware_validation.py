"""One-stage orchestration against mocks; no qi import or robot connection."""
import asyncio
import io
import json
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,Mock,patch

from robot_services.hardware_validation import ValidationOptions,validate_stage,main
from robot_services.models import HardwareMotionState,PostureResult,PostureOutcome,OperatingMode,RobotStatus
from robot_services.simulation import SimulationRobotService
from robot_services.camera_stream import CameraFrame
from robot_services.qi_service import QiRobotService
from test_qi_service import FakeSession,FakeFuture


class ValidationConfigurationTests(unittest.TestCase):
    def test_default_is_inspection_and_active_stages_require_both_gates(self):
        self.assertEqual(ValidationOptions("robot.test").stage,"inspect")
        for stage in ("posture","move","stop","camera"):
            for extra in ({},{"supervised":True},{"confirm_host":"robot.test"},{"supervised":True,"confirm_host":"other"}):
                with self.assertRaises(ValueError):ValidationOptions("robot.test",stage=stage,**extra)

    def test_invalid_action_bounds_and_cross_stage_options(self):
        for extra in ({"stage":"move","command":"sideways"},{"stage":"posture","posture":"Rest"},
                      {"speed":1},{"duration":2},{"duration":float("nan")},{"frames":0},
                      {"command":"forward"},{"camera":True}):
            kwargs=dict(host="robot.test",supervised=True,confirm_host="robot.test");kwargs.update(extra)
            with self.assertRaises(ValueError):ValidationOptions(**kwargs)

    def test_rejected_cli_does_not_construct_live_service(self):
        with tempfile.TemporaryDirectory() as folder,patch("robot_services.hardware_validation.make_service") as factory:
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(["--host","robot.test","--stage","move","--command","forward","--output",folder+"/report"])
            factory.assert_not_called()


class ValidationStageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        sim=SimulationRobotService();await sim.connect()
        snapshot=replace(await sim.read_telemetry(),mode=OperatingMode.HARDWARE);await sim.disconnect()
        self.service=Mock(connect=AsyncMock(return_value=RobotStatus(OperatingMode.HARDWARE,True,False)),
            disconnect=AsyncMock(),inspect_identity=AsyncMock(return_value={"robot_name":{"value":"lab-nao","error":None},
                "system_version":{"value":"2.8-test","error":None}}),
            inspect_services=AsyncMock(return_value={"ALBattery":True,"ALMemory":True,"ALMotion":True}),
            read_telemetry=AsyncMock(return_value=snapshot),get_status=AsyncMock(return_value=RobotStatus(OperatingMode.HARDWARE,True,False)),
            start_motion=AsyncMock(return_value=HardwareMotionState("forward")),
            stop_motion=AsyncMock(return_value=HardwareMotionState(active=False)),
            set_posture=AsyncMock(return_value=PostureResult("Stand",PostureOutcome.COMPLETED_VERIFIED,"Stand")),
            last_motion_state=HardwareMotionState(active=False))
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        self.path=Path(self.folder.name)

    async def run_stage(self,stage,**kwargs):
        options=ValidationOptions("robot.test",stage=stage,supervised=stage!="inspect",confirm_host="robot.test" if stage!="inspect" else None,**kwargs)
        return await validate_stage(options,self.path,service_factory=lambda _:self.service,sleep=AsyncMock())

    async def test_inspection_never_actuates_and_saves_telemetry_identity(self):
        result=await self.run_stage("inspect")
        self.assertEqual(result["status"],"completed")
        self.assertIn("telemetry",result["data"])
        self.assertEqual(result["data"]["identity"]["robot_name"]["value"],"lab-nao")
        self.service.start_motion.assert_not_awaited();self.service.set_posture.assert_not_awaited()
        self.service.stop_motion.assert_not_awaited();self.service.disconnect.assert_awaited_once()
        self.assertEqual(json.loads((self.path/"report.json").read_text())["stage"],"inspect")

    async def test_move_sends_once_waits_and_verifies_stop(self):
        result=await self.run_stage("move",command="forward",duration=.2)
        self.assertEqual(result["status"],"completed")
        self.service.start_motion.assert_awaited_once_with("forward",.25)
        self.service.stop_motion.assert_awaited_once()
        self.service.disconnect.assert_awaited_once()
        self.service.set_posture.assert_not_awaited()

    async def test_failed_start_is_not_retried_and_cleanup_runs(self):
        self.service.start_motion.side_effect=RuntimeError("timed out")
        result=await self.run_stage("move",command="turn_left")
        self.assertEqual(result["status"],"failed")
        self.service.start_motion.assert_awaited_once()
        self.service.disconnect.assert_awaited_once()
        self.assertTrue((self.path/"report.json").exists())

    async def test_unverified_stop_fails_report(self):
        self.service.stop_motion.return_value=HardwareMotionState(active=None,uncertain=True)
        result=await self.run_stage("stop")
        self.assertEqual(result["status"],"failed")
        self.assertFalse(result["physical_safety_verified"])

    async def test_only_selected_posture_and_unverified_result(self):
        self.service.set_posture.return_value=PostureResult("Stand",PostureOutcome.UNVERIFIED,"Sit")
        result=await self.run_stage("posture",posture="Stand")
        self.assertEqual(result["status"],"failed")
        self.service.set_posture.assert_awaited_once_with("Stand",.25)
        self.service.start_motion.assert_not_awaited()

    async def test_camera_keeps_metadata_only_and_always_closes(self):
        self.service.open=AsyncMock();self.service.close=AsyncMock()
        self.service.frame=AsyncMock(return_value=CameraFrame(2,1,0,"2026-01-01T00:00:00+00:00","nao-camera-0",b"abcdef"))
        result=await self.run_stage("camera",frames=2)
        self.assertEqual(result["status"],"completed")
        self.assertEqual(len(result["data"]["frames"]),2)
        self.assertNotIn("data",result["data"]["frames"][0])
        self.assertTrue(any(e["outcome"]=="WARNING" for e in result["events"]))
        self.service.close.assert_awaited_once()
        self.service.disconnect.assert_not_awaited()

    async def test_cleanup_failure_changes_status_and_is_saved(self):
        self.service.disconnect.side_effect=RuntimeError("cleanup failed")
        result=await self.run_stage("inspect")
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["events"][-1]["event"],"cleanup")

    async def test_cancelled_movement_preserves_report_and_attempts_cleanup(self):
        self.service.start_motion.side_effect=asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):await self.run_stage("move",command="forward")
        self.service.disconnect.assert_awaited_once()
        self.assertEqual(json.loads((self.path/"report.json").read_text())["status"],"cancelled")

    async def test_identity_reads_only_documented_name_and_version(self):
        session=FakeSession()
        system=Mock(robotName=Mock(return_value=FakeFuture("lab-nao")),systemVersion=Mock(return_value=FakeFuture("2.8-test")))
        original=session.service
        session.service=lambda name,_async: FakeFuture(system) if name=="ALSystem" else original(name,_async=_async)
        service=QiRobotService("robot.test",timeout=.5,session_factory=lambda:session)
        await service.connect()
        try:
            identity=await service.inspect_identity()
            self.assertEqual(identity["system_version"]["value"],"2.8-test")
            system.robotName.assert_called_once_with(_async=True)
            system.systemVersion.assert_called_once_with(_async=True)
        finally:await service.disconnect()

    async def test_camera_open_failure_still_closes_and_records_failure(self):
        self.service.open=AsyncMock(side_effect=RuntimeError("subscription timeout"))
        self.service.close=AsyncMock()
        result=await self.run_stage("camera")
        self.assertEqual(result["status"],"failed")
        self.service.close.assert_awaited_once()

    async def test_identity_absent_is_not_fabricated(self):
        session=FakeSession()
        session.service=lambda name,_async:FakeFuture(error="ALSystem unavailable")
        service=QiRobotService("robot.test",timeout=.5,session_factory=lambda:session)
        await service.connect()
        try:
            result=await service.inspect_identity()
            self.assertIsNone(result["robot_name"]["value"])
            self.assertIsNone(result["system_version"]["value"])
            self.assertIn("unavailable",result["system_version"]["error"])
        finally:await service.disconnect()
