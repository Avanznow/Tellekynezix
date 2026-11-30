"""Bounded pull-based RGB camera transport, independent of movement RPC."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import struct
import uuid

from .qi_service import QiRobotService

MAX_HEADER = 2048
MAX_PIXELS = 640 * 480
MAX_FRAME = MAX_PIXELS * 3


@dataclass(frozen=True)
class CameraFrame:
    width: int
    height: int
    sequence: int
    acquired_at: str
    source: str
    data: bytes

    def header(self):
        return dict(version=1, width=self.width, height=self.height, sequence=self.sequence,
                    acquired_at=self.acquired_at, source=self.source, format="RGB8", size=len(self.data))


def validate_header(header):
    if not isinstance(header, dict) or set(header) != {
            "version", "width", "height", "sequence", "acquired_at", "source", "format", "size"}:
        raise ValueError("Invalid camera header fields")
    for key in ("version", "width", "height", "sequence", "size"):
        if type(header[key]) is not int:
            raise ValueError("Camera dimensions, version, sequence and size must be integers")
    if header["version"] != 1 or header["format"] != "RGB8":
        raise ValueError("Unsupported camera protocol or pixel format")
    w, h = header["width"], header["height"]
    if not 1 <= w <= 640 or not 1 <= h <= 480 or w*h > MAX_PIXELS:
        raise ValueError("Camera dimensions exceed supported limits")
    if header["size"] != w*h*3 or header["sequence"] < 0:
        raise ValueError("Invalid camera frame size or sequence")
    if header["source"] not in ("synthetic", "nao-camera-0", "nao-camera-1"):
        raise ValueError("Unknown camera source")
    stamp = datetime.fromisoformat(header["acquired_at"])
    if stamp.utcoffset() is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError("Camera timestamp must be UTC")
    return header


def encode_frame(frame):
    header = json.dumps(validate_header(frame.header()), allow_nan=False).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("Camera header too large")
    return struct.pack("!I", len(header)) + header + frame.data


async def read_frame(reader, timeout=5):
    async def read():
        length = struct.unpack("!I", await reader.readexactly(4))[0]
        if not 1 <= length <= MAX_HEADER:
            raise ValueError("Camera header exceeds limit")
        header = validate_header(json.loads(await reader.readexactly(length)))
        data = await reader.readexactly(header["size"])
        return CameraFrame(header["width"], header["height"], header["sequence"],
                           header["acquired_at"], header["source"], data)
    return await asyncio.wait_for(read(), timeout)


class SyntheticCameraSource:
    """Changing RGB test frames, explicitly labeled synthetic; no SDK import."""
    def __init__(self):
        self.sequence = 0

    async def open(self):
        pass

    async def frame(self):
        seq = self.sequence
        self.sequence += 1
        row = b"".join(bytes(((x + seq*11) % 256, (seq*17) % 256, 180)) for x in range(320))
        return CameraFrame(320, 240, seq, datetime.now(timezone.utc).isoformat(),
                           "synthetic", row*240)

    async def close(self):
        pass


class QiCameraSource(QiRobotService):
    """Own a separate SDK session/subscription; never resolve ALMotion."""
    def __init__(self, host, port=9559, timeout=5, *, camera=0, fps=5, session_factory=None):
        super().__init__(host, port, timeout, session_factory=session_factory)
        if type(camera) is not int or camera not in (0, 1):
            raise ValueError("camera must be 0 or 1")
        if type(fps) is not int or not 1 <= fps <= 15:
            raise ValueError("fps must be in 1..15")
        self.camera, self.fps = camera, fps
        self._video = self._handle = None
        self._frame_sequence = 0

    async def open(self):
        try:
            await self.connect()
            session = self._require_connection()
            self._video = await self._call(session, session.service, "ALVideoDevice")
            self._handle = await self._call(session, self._video.subscribeCamera,
                    "avatar_" + uuid.uuid4().hex, self.camera, 1, 11, self.fps)
            self._check_session(session)
            if not isinstance(self._handle, str) or not self._handle:
                raise ValueError("NAO camera subscription failed")
        except (Exception, asyncio.CancelledError):
            await self.close()
            raise

    async def frame(self):
        session = self._require_connection()
        if not self._handle:
            raise ValueError("Camera is not subscribed")
        image = await self._call(session, self._video.getImageRemote, self._handle)
        try:
            self._check_session(session)
            if not isinstance(image, (list, tuple)) or len(image) < 7:
                raise ValueError("Invalid NAO image container")
            w, h, layers, colors, sec, usec, data = image[:7]
            if type(layers) is not int or layers != 3 or type(colors) is not int or colors != 11:
                raise ValueError("NAO image must contain three-channel RGB data")
            if type(sec) is not int or type(usec) is not int or sec < 0 or not 0 <= usec < 1000000:
                raise ValueError("Invalid NAO acquisition timestamp")
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise ValueError("Expected binary NAO pixel payload")
            stamp = datetime.fromtimestamp(sec + usec/1000000, timezone.utc).isoformat()
            frame = CameraFrame(w, h, self._frame_sequence, stamp, f"nao-camera-{self.camera}", bytes(data))
            validate_header(frame.header())
            self._frame_sequence += 1
            return frame
        finally:
            await self._call(session, self._video.releaseImage, self._handle)

    async def close(self):
        handle, video, session = self._handle, self._video, self._session
        self._handle = self._video = None
        try:
            if handle and video is not None and session is not None:
                result = await self._call(session, video.unsubscribe, handle)
                if result is False:
                    raise ValueError("NAO camera unsubscribe failed")
        finally:
            await self.disconnect()


@asynccontextmanager
async def camera_server(host="127.0.0.1", port=8766, *, source_factory=SyntheticCameraSource, fps=5, timeout=5):
    if type(fps) is not int or not 1 <= fps <= 15 or timeout <= 0:
        raise ValueError("Invalid camera rate or timeout")
    tasks = set()
    occupied = False

    async def handle(reader, writer):
        nonlocal occupied
        task = asyncio.current_task()
        tasks.add(task)
        source = None
        owned = False
        try:
            if occupied:
                return  # One camera client; do not queue subscriptions.
            occupied = owned = True
            # An explicit frame request is required before SDK acquisition begins.
            request = await asyncio.wait_for(reader.readline(), timeout)
            if request != b"FRAME\n":
                raise ValueError("Expected FRAME request")
            source = source_factory()
            await source.open()
            next_frame_at = asyncio.get_running_loop().time()
            while True:
                await asyncio.sleep(max(0, next_frame_at - asyncio.get_running_loop().time()))
                if reader.at_eof() or writer.is_closing():
                    break
                frame = await source.frame()
                writer.write(encode_frame(frame))
                await asyncio.wait_for(writer.drain(), timeout)
                next_frame_at = asyncio.get_running_loop().time() + 1/fps
                request = await asyncio.wait_for(reader.readline(), timeout)
                if not request:
                    break
                if request != b"FRAME\n":
                    raise ValueError("Expected FRAME request")
        except (Exception, asyncio.CancelledError) as exc:
            if not isinstance(exc, asyncio.CancelledError):
                logging.getLogger(__name__).warning("Camera stream ended: %s", exc)
        finally:
            try:
                if source is not None:
                    await source.close()
            except Exception as exc:
                logging.getLogger(__name__).error("Camera cleanup failed: %s", exc)
            finally:
                if owned:
                    occupied = False
                writer.close()
                try:
                    await asyncio.wait_for(writer.wait_closed(), timeout)
                except Exception:
                    writer.transport.abort()
                tasks.discard(task)

    server = await asyncio.start_server(handle, host, port, limit=32)
    try:
        yield server
    finally:
        server.close()
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)
        await server.wait_closed()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Listen address")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--source", choices=("synthetic", "nao"), default="synthetic")
    parser.add_argument("--robot-host")
    parser.add_argument("--robot-port", type=int, default=9559)
    parser.add_argument("--camera", type=int, choices=(0, 1), default=0)
    parser.add_argument("--fps", type=int, default=5)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.robot_port <= 65535 or not 1 <= args.fps <= 15:
        parser.error("Ports must be 1..65535 and fps must be 1..15")
    if args.source == "nao" and not args.robot_host:
        parser.error("--source nao requires --robot-host")
    factory = SyntheticCameraSource if args.source == "synthetic" else lambda: QiCameraSource(
        args.robot_host, args.robot_port, camera=args.camera, fps=args.fps)
    async def serve():
        async with camera_server(args.host, args.port, source_factory=factory, fps=args.fps):
            print(f"Camera server: {args.source} on {args.host}:{args.port}", flush=True)
            await asyncio.Event().wait()
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
