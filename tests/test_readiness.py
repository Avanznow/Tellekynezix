"""Readiness checks use mock services; no physical robot or microphone access."""
import asyncio
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
import subprocess
import unittest
from unittest.mock import AsyncMock, Mock, patch

from robot_services import readiness
from robot_services.models import OperatingMode
from robot_services.simulation import SimulationRobotService
from robot_services.qi_service import QiRobotService
from test_qi_service import FakeSession, FakeFuture


class ReadinessTests(unittest.TestCase):
    def test_offline_sdk_creation_never_connects(self):
        session = Mock()
        with patch.object(readiness.importlib, "import_module", return_value=Mock(Session=Mock(return_value=session))):
            checks = readiness.offline_checks()
        session.connect.assert_not_called()
        self.assertTrue(any(x["check"] == "qi SDK" and x["status"] == "PASS" for x in checks))
        self.assertTrue(any(x["status"] == "NOT TESTED" for x in checks))

    def test_missing_sdk_is_failure(self):
        with patch.object(readiness.importlib, "import_module", side_effect=ImportError("qi missing")):
            checks = readiness.offline_checks()
        self.assertTrue(any(x["status"] == "FAIL" and x["check"] == "qi SDK" for x in checks))

    def test_cli_requires_explicit_host_and_valid_settings(self):
        for args in (["--mode", "read-only"], ["--timeout", "nan"], ["--port", "0"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                readiness.main(args)
            self.assertEqual(caught.exception.code, 2)

    def test_probe_timeout_and_crash_fail_without_retry(self):
        for effect in (subprocess.TimeoutExpired("probe", 1), None):
            result = Mock(returncode=1, stdout="", stderr="SDK crash")
            with patch.object(readiness.subprocess, "run", side_effect=effect, return_value=result) as run:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(readiness.main(["--json"]), 1)
                self.assertEqual(run.call_count, 1)

    def test_json_report_and_sdk_log_noise(self):
        checks = [readiness.item("Robot connection", "NOT TESTED", "Offline")]
        result = Mock(returncode=0, stdout="SDK log\nREADINESS_RESULT=" + json.dumps(checks), stderr="warning")
        output = io.StringIO()
        with patch.object(readiness.subprocess, "run", return_value=result) as run, redirect_stdout(output):
            self.assertEqual(readiness.main(["--json"]), 0)
        report = json.loads(output.getvalue())
        self.assertFalse(report["physical_readiness_verified"])
        self.assertNotIn("--host", run.call_args.args[0])
        self.assertEqual(report["checks"], checks)

    def test_invalid_host_and_offline_failure_prevent_connection(self):
        with patch.object(readiness, "offline_checks", return_value=[]):
            checks = readiness.worker("read-only", "http://robot", 9559, 1)
        self.assertTrue(any(x["status"] == "FAIL" for x in checks))
        with patch.object(readiness, "offline_checks", return_value=[readiness.item("SDK", "FAIL", "missing")]), patch.object(readiness, "connection_checks") as check:
            readiness.worker("read-only", "robot.test", 9559, 1)
            check.assert_not_called()


class ReadinessAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def make_service(self):
        sim = SimulationRobotService()
        await sim.connect()
        snapshot = replace(await sim.read_telemetry(), mode=OperatingMode.HARDWARE)
        await sim.disconnect()
        return Mock(connect=AsyncMock(return_value=Mock(connected=True)),
                    get_status=AsyncMock(return_value=Mock(connected=True)),
                    inspect_services=AsyncMock(return_value={"ALBattery": True, "ALMemory": True,
                        "ALRobotPosture": False, "ALMotion": False, "ALVideoDevice": False}),
                    read_telemetry=AsyncMock(return_value=snapshot), disconnect=AsyncMock())

    async def test_read_only_report_and_missing_optional_services(self):
        service = await self.make_service()
        checks = await readiness.connection_checks(service)
        service.disconnect.assert_awaited_once()
        service.set_posture.assert_not_called()
        service.start_motion.assert_not_called()
        self.assertFalse(any(x["status"] == "FAIL" for x in checks))
        self.assertTrue(any(x["check"] == "ALMotion" and x["status"] == "WARNING" for x in checks))

    async def test_connection_and_cleanup_failures_reported(self):
        service = await self.make_service()
        service.connect.side_effect = RuntimeError("Connection refused")
        service.disconnect.side_effect = RuntimeError("Close failed")
        checks = await readiness.connection_checks(service)
        self.assertEqual(sum(x["status"] == "FAIL" for x in checks), 2)
        service.read_telemetry.assert_not_awaited()
        service.disconnect.assert_awaited_once()

    async def test_cancellation_always_disconnects(self):
        service = await self.make_service()
        service.read_telemetry.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await readiness.connection_checks(service)
        service.disconnect.assert_awaited_once()

    async def test_service_probe_only_resolves_names(self):
        session = FakeSession()
        service = QiRobotService("robot.test", timeout=.5, session_factory=lambda:session)
        await service.connect()
        try:
            found = await service.inspect_services()
            self.assertTrue(found["ALBattery"])
            self.assertFalse(found["ALMemory"])
            self.assertEqual(session.battery.calls, [])
            self.assertEqual([x[1] for x in session.calls if x[0] == "service"],
                             ["ALBattery", "ALMemory", "ALRobotPosture", "ALMotion", "ALVideoDevice"])
        finally:
            await service.disconnect()

    async def test_missing_required_service_is_failure(self):
        service = await self.make_service()
        service.inspect_services.return_value = {"ALBattery": False, "ALMemory": True}
        checks = await readiness.connection_checks(service)
        self.assertTrue(any(x["check"] == "ALBattery" and x["status"] == "FAIL" for x in checks))
        service.disconnect.assert_awaited_once()

    async def test_service_probe_timeout_and_lost_connection(self):
        session = FakeSession()
        service = QiRobotService("robot.test", timeout=.5, session_factory=lambda:session)
        await service.connect()
        session.service = Mock(return_value=FakeFuture(pending=True))
        session.connected = False
        try:
            with self.assertRaises(Exception):
                await service.inspect_services()
        finally:
            await service.disconnect()
