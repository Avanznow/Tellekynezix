"""Mock SDK locomotion checks; never import qi or contact a physical robot."""
import asyncio
import math
import unittest
from unittest.mock import Mock

from robot_services.errors import RobotBusyError, RobotServiceError, UnsupportedOperationError
from robot_services.qi_motion import QiMotionService
from test_qi_service import FakeSession, FakeFuture


class MotionProxy:
    def __init__(self):
        self.active = False
        self.calls = []
        self.move_future = None
        self.stop_result = True
        self.stays_active = False

    def moveToward(self, x, y, theta, *, _async):
        assert _async is True
        self.calls.append(("moveToward", x, y, theta))
        self.active = True
        return self.move_future or FakeFuture()

    def stopMove(self, *, _async):
        assert _async is True
        self.calls.append(("stopMove",))
        if self.stop_result is True and not self.stays_active:
            self.active = False
        return FakeFuture(self.stop_result)

    def moveIsActive(self, *, _async):
        assert _async is True
        self.calls.append(("moveIsActive",))
        return FakeFuture(self.active)


class PostureProxy:
    def __init__(self):
        self.name = "Stand"
        self.calls = []

    def getPosture(self, *, _async):
        self.calls.append(("getPosture",))
        return FakeFuture(self.name)

    def goToPosture(self, name, speed, *, _async):
        self.calls.append(("goToPosture", name, speed))
        self.name = name
        return FakeFuture(True)


class MotionSession(FakeSession):
    def __init__(self):
        super().__init__()
        self.motion = MotionProxy()
        self.posture = PostureProxy()

    def service(self, name, *, _async):
        if name == "ALMotion":
            self.calls.append(("service", name))
            return FakeFuture(self.motion)
        return super().service(name, _async=_async)


class QiMotionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = MotionSession()
        self.service = QiMotionService("robot.test", timeout=.5, enable_motion=True,
                                       enable_posture=True, session_factory=lambda:self.session)
        await self.service.connect()

    async def asyncTearDown(self):
        # Keep cleanup independent of deliberately broken test proxies.
        self.session.motion.stop_result = True
        self.session.motion.stays_active = False
        self.session.motion.active = False
        self.session.connected = True
        await self.service.disconnect()

    async def test_default_disabled_and_configuration(self):
        service = QiMotionService("robot.test")
        self.assertEqual(await service.get_motion_capabilities(), ())
        with self.assertRaises(UnsupportedOperationError):
            await service.start_motion("forward")
        for kwargs in ({"enable_motion": 1}, {"max_speed": True}, {"max_speed": math.nan},
                       {"max_speed": 0}, {"max_speed": 1.1}):
            with self.assertRaises(ValueError):
                QiMotionService("robot.test", **kwargs)

    async def test_each_direction_and_normalized_speed_cap(self):
        for command, expected in (("forward", (.1, 0., 0.)), ("backward", (-.1, 0., 0.)),
                                  ("turn_left", (0., 0., .1)), ("turn_right", (0., 0., -.1))):
            accepted = await self.service.start_motion(command)
            self.assertIsNone(accepted.active)
            self.assertFalse(accepted.uncertain)
            self.assertEqual(accepted.requested_action, command)
            self.assertEqual([x for x in self.session.motion.calls if x[0]=="moveToward"][-1][1:], expected)
            self.assertTrue((await self.service.get_motion_state()).active)
            self.assertTrue((await self.service.get_status()).busy)
            await self.service.stop_motion()
        self.assertFalse(any(x[0]=="goToPosture" for x in self.session.posture.calls))

    async def test_invalid_requests_do_not_send_commands(self):
        for speed in (0, -1, 1.1, True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                await self.service.start_motion("forward", speed)
        with self.assertRaises(UnsupportedOperationError):
            await self.service.start_motion("sideways")
        self.assertEqual(self.session.motion.calls, [])

    async def test_sitting_or_unknown_posture_never_automatically_stands(self):
        for posture in ("Sit", "Unknown", None):
            self.session.posture.name = posture
            with self.assertRaises(RobotBusyError):
                await self.service.start_motion("forward")
        self.assertFalse(any(x[0]=="moveToward" for x in self.session.motion.calls))
        self.assertFalse(any(x[0]=="goToPosture" for x in self.session.posture.calls))

    async def test_external_movement_is_not_overwritten(self):
        self.session.motion.active = True
        with self.assertRaises(RobotBusyError):
            await self.service.start_motion("forward")
        self.assertEqual(self.session.motion.calls, [("moveIsActive",)])

    async def test_switch_confirms_stop_before_new_command(self):
        await self.service.start_motion("forward")
        self.session.motion.calls.clear()
        await self.service.start_motion("turn_left")
        self.assertEqual([x[0] for x in self.session.motion.calls],
                         ["moveIsActive", "stopMove", "moveIsActive", "moveToward"])

    async def test_stop_verifies_inactivity_without_stand_command(self):
        await self.service.start_motion("backward")
        stopped = await self.service.stop_motion()
        self.assertIs(stopped.active, False)
        self.assertFalse(stopped.uncertain)
        self.assertIsNone(stopped.requested_action)
        self.assertFalse((await self.service.get_status()).busy)
        self.assertFalse(any(x[0]=="goToPosture" for x in self.session.posture.calls))

    async def test_failed_or_unverified_stop_blocks_new_movement(self):
        for result, remains in ((False, False), (True, True), (None, False)):
            await self.service.start_motion("forward")
            self.session.motion.stop_result = result
            self.session.motion.stays_active = remains
            with self.assertRaises(RobotServiceError):
                await self.service.stop_motion()
            self.assertTrue(self.service.last_motion_state.uncertain)
            with self.assertRaises(RobotBusyError):
                await self.service.start_motion("backward")
            self.session.motion.stop_result = True
            self.session.motion.stays_active = False
            await self.service.stop_motion()

    async def test_timeout_is_unknown_no_retry_and_late_reply_ignored(self):
        self.service.timeout = .1
        pending = FakeFuture(pending=True)
        self.session.motion.move_future = pending
        with self.assertRaises(RobotServiceError):
            await self.service.start_motion("forward")
        pending.finish()
        await asyncio.sleep(.02)
        self.assertTrue(self.service.last_motion_state.uncertain)
        self.assertEqual(sum(x[0]=="moveToward" for x in self.session.motion.calls), 1)
        with self.assertRaises(RobotBusyError):
            await self.service.set_posture("Sit", .3)
        await self.service.stop_motion()
        self.assertFalse(self.service.last_motion_state.uncertain)

    async def test_cancellation_blocks_new_commands_until_verified_stop(self):
        self.session.motion.move_future = FakeFuture(pending=True)
        task = asyncio.create_task(self.service.start_motion("forward"))
        while not any(x[0]=="moveToward" for x in self.session.motion.calls):
            await asyncio.sleep(.001)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(self.service.last_motion_state.uncertain)
        with self.assertRaises(RobotBusyError):
            await self.service.start_motion("forward")
        await self.service.stop_motion()

    async def test_disconnect_stops_before_close_and_never_replays(self):
        await self.service.start_motion("forward")
        await self.service.disconnect()
        self.assertIn(("stopMove",), self.session.motion.calls)
        self.assertFalse(self.service.last_motion_state.uncertain)
        count = sum(x[0]=="moveToward" for x in self.session.motion.calls)
        await self.service.connect()
        self.assertEqual(sum(x[0]=="moveToward" for x in self.session.motion.calls), count)

    async def test_failed_disconnect_still_closes_and_retains_unknown_after_reconnect(self):
        await self.service.start_motion("forward")
        self.session.motion.stop_result = False
        with self.assertRaises(RobotServiceError):
            await self.service.disconnect()
        self.assertFalse(self.session.connected)
        self.assertTrue(self.service.last_motion_state.uncertain)
        await self.service.connect()
        with self.assertRaises(RobotBusyError):
            await self.service.start_motion("forward")
        self.session.motion.stop_result = True
        await self.service.stop_motion()

    async def test_connection_loss_reports_unknown(self):
        await self.service.start_motion("forward")
        self.session.connected = False
        self.assertFalse((await self.service.get_status()).connected)
        self.assertTrue(self.service.last_motion_state.uncertain)

    async def test_posture_and_motion_do_not_overlap(self):
        await self.service.start_motion("forward")
        with self.assertRaises(RobotBusyError):
            await self.service.set_posture("Sit", .3)
        await self.service.stop_motion()
        result = await self.service.set_posture("Sit", .3)
        self.assertEqual(result.observed_posture, "Sit")

    async def test_competing_command_rejected_while_stop_waits_for_inflight_start(self):
        pending = FakeFuture(pending=True)
        self.session.motion.move_future = pending
        start = asyncio.create_task(self.service.start_motion("forward"))
        while not any(x[0]=="moveToward" for x in self.session.motion.calls):
            await asyncio.sleep(.001)
        with self.assertRaises(RobotBusyError):
            await self.service.start_motion("turn_left")
        stop = asyncio.create_task(self.service.stop_motion())
        pending.finish()
        await start
        state = await stop
        self.assertIs(state.active, False)

    async def test_cancelled_disconnect_closes_even_while_start_is_pending(self):
        pending = FakeFuture(pending=True)
        self.session.motion.move_future = pending
        start = asyncio.create_task(self.service.start_motion("forward"))
        while not any(x[0]=="moveToward" for x in self.session.motion.calls):
            await asyncio.sleep(.001)
        disconnect = asyncio.create_task(self.service.disconnect())
        await asyncio.sleep(.01)
        disconnect.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await disconnect
        with self.assertRaises(RobotServiceError):
            await start
        self.assertFalse(self.session.connected)
        self.assertTrue(self.service.last_motion_state.uncertain)
        pending.finish()
        await asyncio.sleep(.01)
        self.assertTrue(self.service.last_motion_state.uncertain)

    async def test_bad_acknowledgement_and_activity_are_not_verified(self):
        self.session.motion.move_future = FakeFuture(False)
        with self.assertRaises(RobotServiceError):
            await self.service.start_motion("forward")
        self.assertTrue(self.service.last_motion_state.uncertain)
        self.session.motion.move_future = None
        await self.service.stop_motion()
        original = self.session.motion.moveIsActive
        self.session.motion.moveIsActive = Mock(return_value=FakeFuture("no"))
        with self.assertRaises(RobotServiceError):
            await self.service.get_motion_state()
        self.assertTrue(self.service.last_motion_state.uncertain)
        self.session.motion.moveIsActive = original

    async def test_missing_motion_service_never_sends_actuation(self):
        original = self.session.service
        self.session.service = Mock(return_value=FakeFuture(error="ALMotion unavailable"))
        with self.assertRaises(RobotServiceError):
            await self.service.start_motion("forward")
        self.assertEqual(self.session.motion.calls, [])
        self.session.service = original

    async def test_lost_connection_after_external_activity_marks_unknown(self):
        self.session.motion.active = True
        observed = await self.service.get_motion_state()
        self.assertTrue(observed.active)
        self.assertIsNone(observed.requested_action)
        self.session.connected = False
        self.assertFalse((await self.service.get_status()).connected)
        self.assertTrue(self.service.last_motion_state.uncertain)
        self.assertIsNone(self.service.last_motion_state.active)

    async def test_switch_does_not_send_new_direction_when_stop_fails(self):
        await self.service.start_motion("forward")
        self.session.motion.calls.clear()
        self.session.motion.stop_result = False
        with self.assertRaises(RobotServiceError):
            await self.service.start_motion("turn_right")
        self.assertFalse(any(x[0] == "moveToward" for x in self.session.motion.calls))
        self.assertTrue(self.service.last_motion_state.uncertain)
