"""Camera contract, SDK-shaped acquisition and real localhost transport."""
import asyncio
from datetime import datetime, timezone
import json
import struct
import unittest

from robot_services.camera_stream import (CameraFrame, SyntheticCameraSource, QiCameraSource,
                                         camera_server, encode_frame, read_frame, validate_header)
from test_qi_service import FakeSession, FakeFuture


class VideoProxy:
    def __init__(self):
        self.calls = []
        self.image = [2, 1, 3, 11, 100, 123, b"abcdef"]
        self.handle = "returned-handle"
    def subscribeCamera(self, *args, _async):
        self.calls.append(("subscribe", args))
        return FakeFuture(self.handle)
    def getImageRemote(self, handle, *, _async):
        self.calls.append(("get", handle))
        return FakeFuture(self.image)
    def releaseImage(self, handle, *, _async):
        self.calls.append(("release", handle))
        return FakeFuture(True)
    def unsubscribe(self, handle, *, _async):
        self.calls.append(("unsubscribe", handle))
        return FakeFuture(True)


class CameraContractTests(unittest.TestCase):
    def test_rejects_invalid_dimensions_payload_timestamp_and_format(self):
        frame = CameraFrame(2, 1, 0, datetime.now(timezone.utc).isoformat(), "synthetic", b"abcdef")
        self.assertTrue(encode_frame(frame))
        for key, value in (("width", True), ("height", 99999), ("size", 7), ("version", 2),
                           ("sequence", -1), ("format", "BGR"), ("acquired_at", "2026-01-01"),
                           ("source", "unknown")):
            header = frame.header(); header[key] = value
            with self.assertRaises(ValueError):
                validate_header(header)


class CameraSdkTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = FakeSession()
        self.video = VideoProxy()
        original = self.session.service
        self.session.service = lambda name, _async: (FakeFuture(self.video) if name == "ALVideoDevice"
                                                     else original(name, _async=_async))
        self.source = QiCameraSource("robot.test", timeout=.5, session_factory=lambda:self.session)

    async def asyncTearDown(self):
        await self.source.close()

    async def test_subscription_rgb_timestamp_release_and_unsubscribe(self):
        self.assertFalse(self.session.calls)
        await self.source.open()
        frame = await self.source.frame()
        self.assertEqual((frame.width, frame.height, frame.data, frame.source), (2, 1, b"abcdef", "nao-camera-0"))
        self.assertEqual(self.video.calls[0][1][1:], (0, 1, 11, 5))
        self.assertEqual(self.video.calls[-1], ("release", "returned-handle"))
        await self.source.close()
        self.assertEqual(self.video.calls[-1], ("unsubscribe", "returned-handle"))
        self.assertFalse(self.session.connected)

    async def test_invalid_frame_still_releases_and_closes(self):
        await self.source.open()
        for image in (None, [2,1,3,11,100,0,b"short"], [2,1,3,13,100,0,b"abcdef"],
                      [2,1,3,11,100,1000000,b"abcdef"]):
            self.video.image = image
            with self.assertRaises(ValueError):
                await self.source.frame()
            self.assertEqual(self.video.calls[-1][0], "release")

    async def test_unsubscribe_failure_still_disconnects(self):
        await self.source.open()
        self.video.unsubscribe = lambda handle, _async: FakeFuture(False)
        with self.assertRaises(ValueError):
            await self.source.close()
        self.assertFalse(self.session.connected)

    async def test_failed_subscription_closes_session(self):
        self.video.handle = ""
        with self.assertRaises(ValueError):
            await self.source.open()
        self.assertFalse(self.session.connected)


class CameraTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_synthetic_frames_and_clean_client_shutdown(self):
        sources = []
        class Source(SyntheticCameraSource):
            closed = False
            async def close(self): self.closed = True
        def factory():
            source = Source(); sources.append(source); return source
        async with camera_server(port=0, source_factory=factory, fps=15) as server:
            reader, writer = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1])
            self.assertEqual(sources, [])
            writer.write(b"FRAME\n"); await writer.drain()
            first = await read_frame(reader)
            writer.write(b"FRAME\n"); await writer.drain()
            second = await read_frame(reader)
            self.assertGreater(second.sequence, first.sequence)
            self.assertNotEqual(first.data, second.data)
            self.assertEqual(len(first.data), 320*240*3)
            writer.close(); await writer.wait_closed()
            await asyncio.sleep(.15)
            self.assertTrue(sources[0].closed)

    async def test_invalid_request_does_not_open_source(self):
        opened = []
        def factory(): opened.append(True); return SyntheticCameraSource()
        async with camera_server(port=0, source_factory=factory) as server:
            reader, writer = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1])
            writer.write(b"BAD\n"); await writer.drain()
            self.assertEqual(await asyncio.wait_for(reader.read(), 1), b"")
            self.assertEqual(opened, [])
            writer.close(); await writer.wait_closed()

    async def test_rejects_second_client_and_server_shutdown_closes_source(self):
        closed = []
        class Source(SyntheticCameraSource):
            async def close(self): closed.append(True)
        async with camera_server(port=0, source_factory=Source) as server:
            port = server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"FRAME\n"); await writer.drain(); await read_frame(reader)
            reader2, writer2 = await asyncio.open_connection("127.0.0.1", port)
            self.assertEqual(await asyncio.wait_for(reader2.read(), 1), b"")
            writer2.close(); await writer2.wait_closed()
        self.assertTrue(closed)
        self.assertEqual(await asyncio.wait_for(reader.read(), 1), b"")
        writer.close(); await writer.wait_closed()

    async def test_fragmented_frame_and_oversize_or_truncated_header(self):
        frame = await SyntheticCameraSource().frame()
        packet = encode_frame(frame)
        reader = asyncio.StreamReader()
        async def feed():
            for i in range(0, len(packet), 211):
                reader.feed_data(packet[i:i+211]); await asyncio.sleep(0)
        task = asyncio.create_task(feed())
        result = await read_frame(reader)
        await task
        self.assertEqual(result, frame)
        reader = asyncio.StreamReader(); reader.feed_data(struct.pack("!I", 99999))
        with self.assertRaises(ValueError): await read_frame(reader)
        reader = asyncio.StreamReader(); reader.feed_data(b"xx"); reader.feed_eof()
        with self.assertRaises(asyncio.IncompleteReadError): await read_frame(reader)

    async def test_frame_timeout(self):
        with self.assertRaises(TimeoutError):
            await read_frame(asyncio.StreamReader(), timeout=.01)

    async def test_simulation_commands_continue_on_separate_connection(self):
        from robot_services.simulation_rpc import simulation_server
        from robot_services.remote_simulation import RemoteSimulationService
        async with camera_server(port=0, fps=15) as video, simulation_server(port=0) as motion:
            reader, writer = await asyncio.open_connection("127.0.0.1", video.sockets[0].getsockname()[1])
            service = RemoteSimulationService("127.0.0.1", motion.sockets[0].getsockname()[1])
            try:
                await service.connect()
                writer.write(b"FRAME\n"); await writer.drain()
                frame = await read_frame(reader)
                self.assertEqual(frame.source, "synthetic")
                result = await service.set_posture("Stand", .5)
                self.assertEqual(result.observed_posture, "Stand")
                await service.start_motion("forward")
                self.assertTrue((await service.get_status()).busy)
                writer.write(b"FRAME\n"); await writer.drain()
                self.assertGreater((await read_frame(reader)).sequence, frame.sequence)
                await service.stop_motion()
                self.assertFalse((await service.get_status()).busy)
            finally:
                writer.close(); await writer.wait_closed()
                await service.disconnect()

    async def test_idle_viewer_times_out_and_releases_source(self):
        closed = []
        class Source(SyntheticCameraSource):
            async def close(self): closed.append(True)
        async with camera_server(port=0, source_factory=Source, fps=15, timeout=.1) as server:
            reader, writer = await asyncio.open_connection("127.0.0.1", server.sockets[0].getsockname()[1])
            writer.write(b"FRAME\n"); await writer.drain()
            await read_frame(reader)
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")
            self.assertTrue(closed)
            writer.close(); await writer.wait_closed()
