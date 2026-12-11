"""
Camera Controller for Tello Drone
Handles camera streaming, the forward / bird's-eye camera switch, photo capture,
a drone-free test feed (webcam, a video file or a synthetic pattern) for checking
the panel, and the five-minute delivery evaluation shared with the NAO camera panel.
"""
import base64
import math
import os
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, Property, QTimer, QUrl, Signal, Slot
from djitellopy import Tello

from robot_services.camera_evaluation import CameraEvaluationRecorder

FORWARD = "forward"
DOWN = "down"
CAPTURE_DIR = "captures"
DOWN_SIZE = (320, 240)   # the Tello's downward camera is 320x240 greyscale


class CameraController(QObject):
    # Signals for QML communication
    frameReady = Signal(str)               # data:image/jpeg;base64,... for the QML Image
    streamStatusChanged = Signal(bool)     # Stream on/off status
    cameraDirectionChanged = Signal(str)   # "forward" or "down"
    testFeedChanged = Signal(bool)         # True while the stand-in feed runs instead of the drone
    logMessage = Signal(str)               # Log messages

    def __init__(self, tello_instance=None):
        super().__init__()
        self.tello = tello_instance
        self.is_streaming = False
        self.frame_reader = None
        self._direction = FORWARD
        self._last_frame = None
        # test feed (no drone): webcam capture or synthetic frames
        self._test_feed = False
        self._capture = None
        self._video_path = None       # a looping test video file instead of the webcam
        self._test_t0 = 0.0
        self.frame_timer = QTimer()
        self.frame_timer.timeout.connect(self.process_frame)
        # delivery statistics only (frame sizes, timing, events); never keeps pixels
        self._evaluation = CameraEvaluationRecorder(self)
        self._evaluation.logMessage.connect(self.logMessage)

    def set_tello_instance(self, tello_instance):
        """Set the Tello drone instance"""
        self.tello = tello_instance

    # ------------------------------------------------------------------ QML properties
    def _get_direction(self):
        return self._direction

    cameraDirection = Property(str, _get_direction, notify=cameraDirectionChanged)

    def _get_streaming(self):
        return self.is_streaming

    streaming = Property(bool, _get_streaming, notify=streamStatusChanged)

    def _get_test_feed(self):
        return self._test_feed

    testFeed = Property(bool, _get_test_feed, notify=testFeedChanged)

    @Property(QObject, constant=True)
    def evaluation(self):
        return self._evaluation

    def _source_name(self):
        if not self._test_feed:
            return "tello"
        if self._video_path:
            return "test_video"
        return "test_webcam" if self._capture is not None else "test_synthetic"

    @Slot()
    def startEvaluation(self):
        """Five minutes of delivery statistics for the running stream."""
        if not self.is_streaming:
            self.logMessage.emit("Start a stream (or the test feed) before evaluating")
            return
        self._evaluation.begin(dict(source=self._source_name(), direction=self._direction))

    # ------------------------------------------------------------------ streaming
    @Slot()
    def start_camera_stream(self):
        """Start the camera stream from Tello drone"""
        if self.tello is None:
            self.logMessage.emit("Error: Tello drone not connected")
            return

        if self.is_streaming:
            self.logMessage.emit("Camera stream already running" if not self._test_feed
                                 else "Test feed is running: stop it before starting the drone stream")
            return

        try:
            self.tello.streamon()
            self.frame_reader = self.tello.get_frame_read()
            self.is_streaming = True
            self.streamStatusChanged.emit(True)
            self.frame_timer.start(33)  # ~30 FPS
            self.logMessage.emit("Camera stream started")
            self._evaluation.record_event("stream_started", "tello")
            # the aircraft resets to the forward camera when the stream starts
            if self._direction == DOWN:
                threading.Thread(target=self._apply_direction, args=(DOWN,), daemon=True).start()
        except Exception as e:
            self.logMessage.emit(f"Error starting camera stream: {e}")
            self.is_streaming = False
            self.frame_reader = None
            self.streamStatusChanged.emit(False)

    @Slot()
    def stop_camera_stream(self):
        """Stop the camera stream (drone or test feed)"""
        if not self.is_streaming:
            return

        try:
            self.frame_timer.stop()
            self.frame_reader = None
            if self._test_feed:
                self._stop_test_source()
                self._test_feed = False
                self.testFeedChanged.emit(False)
                self.logMessage.emit("Test feed stopped")
            else:
                if self.tello:
                    self.tello.streamoff()
                self.logMessage.emit("Camera stream stopped")
            self.is_streaming = False
            self._last_frame = None
            self.streamStatusChanged.emit(False)
            self._evaluation.record_event("stream_stopped")
        except Exception as e:
            self.logMessage.emit(f"Error stopping camera stream: {e}")

    def process_frame(self):
        """Encode the latest frame and hand it to QML as a data URI"""
        if not self.is_streaming:
            return

        try:
            if self._test_feed:
                frame = self._next_test_frame()
            else:
                if self.frame_reader is None:
                    return
                frame = self.frame_reader.frame
            if frame is None:
                return
            if self._test_feed and self._direction == DOWN:
                frame = self._as_downward_camera(frame)
            self._last_frame = frame
            self._evaluation.frame(frame.shape[1], frame.shape[0], self._source_name())
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return
            self.frameReady.emit("data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"))
        except Exception as e:
            self.logMessage.emit(f"Error processing frame: {e}")

    # ------------------------------------------------------------------ bird's-eye switch
    @Slot(str)
    def set_camera_direction(self, direction: str):
        """Select the forward camera or the downward (bird's-eye) camera.

        The choice is applied immediately in the UI and sent to the aircraft
        while a stream is running (or when the next stream starts).  The
        downward camera exists on the Tello EDU and Tello TT (SDK 2.0+); if the
        aircraft rejects the command the panel falls back to the forward camera.
        The command is sent from a worker thread so a slow or absent drone
        (7 s command timeout) never freezes the GUI.
        """
        direction = DOWN if direction in (DOWN, "downward", "birdseye") else FORWARD
        if direction == self._direction:
            return
        self._direction = direction
        self.cameraDirectionChanged.emit(direction)
        if self._test_feed:
            self.logMessage.emit("Test feed: bird's-eye view (320x240 greyscale)" if direction == DOWN
                                 else "Test feed: forward view")
            return
        if not self.is_streaming:
            self.logMessage.emit("Bird's-eye camera selected: applied when the stream starts"
                                 if direction == DOWN else "Forward camera selected")
            return
        threading.Thread(target=self._apply_direction, args=(direction,), daemon=True).start()

    def _apply_direction(self, direction: str):
        """Worker-thread body: push the camera choice to the aircraft."""
        if self._send_direction(direction):
            return
        if direction == DOWN and self._direction == DOWN:
            # the aircraft refused the downward camera: fall back to forward
            self._direction = FORWARD
            self.cameraDirectionChanged.emit(FORWARD)

    def _send_direction(self, direction: str) -> bool:
        if self.tello is None:
            self.logMessage.emit("Error: Tello drone not connected")
            return False
        try:
            self.tello.set_video_direction(Tello.CAMERA_DOWNWARD if direction == DOWN else Tello.CAMERA_FORWARD)
        except Exception as e:
            if direction == DOWN:
                self.logMessage.emit(f"Bird's-eye camera not available: {e} (requires a Tello EDU / TT)")
            else:
                self.logMessage.emit(f"Error selecting forward camera: {e}")
            return False
        self.logMessage.emit("Bird's-eye (downward) camera active" if direction == DOWN else "Forward camera active")
        return True

    # ------------------------------------------------------------------ test feed (no drone needed)
    @Slot()
    def start_test_feed(self):
        """Feed the panel without a drone: the first webcam if one is present,
        otherwise a synthetic moving pattern.  The bird's-eye switch turns the
        feed into 320x240 greyscale, like the real downward camera."""
        if self.is_streaming:
            self.logMessage.emit("Test feed already running" if self._test_feed
                                 else "Drone stream is running: stop it before starting the test feed")
            return
        self._capture = None
        # AVATAR_CAMERA_TEST_SOURCE=synthetic skips the webcam (handy for automated checks)
        use_webcam = os.environ.get("AVATAR_CAMERA_TEST_SOURCE", "auto").strip().lower() != "synthetic"
        try:
            cap = None
            if use_webcam:
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                ok, _ = cap.read()
                if ok:
                    self._capture = cap
                else:
                    cap.release()
        except Exception as e:
            self.logMessage.emit(f"Webcam not available ({e}); using synthetic pattern")
        self._test_t0 = time.time()
        self._test_feed = True
        self.is_streaming = True
        self.testFeedChanged.emit(True)
        self.streamStatusChanged.emit(True)
        self.frame_timer.start(33)
        self.logMessage.emit("Test feed started: webcam" if self._capture is not None
                             else "Test feed started: synthetic pattern (no webcam found)")
        self._evaluation.record_event("stream_started", self._source_name())

    @Slot(QUrl)
    def start_test_video(self, url):
        """Feed the panel from a local video file, looping, instead of the drone or webcam."""
        if self.is_streaming:
            self.logMessage.emit("Test feed already running" if self._test_feed
                                 else "Drone stream is running: stop it before starting a test video")
            return
        path = url.toLocalFile() if isinstance(url, QUrl) else str(url)
        if not path or not os.path.isfile(path):
            self.logMessage.emit(f"Test video not found: {path}")
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.logMessage.emit(f"Cannot open test video: {os.path.basename(path)}")
            return
        self._capture = cap
        self._video_path = path
        self._test_t0 = time.time()
        self._test_feed = True
        self.is_streaming = True
        self.testFeedChanged.emit(True)
        self.streamStatusChanged.emit(True)
        self.frame_timer.start(33)
        self.logMessage.emit(f"Test feed started: video {os.path.basename(path)}")
        self._evaluation.record_event("stream_started", "test_video")

    def _stop_test_source(self):
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None
        self._video_path = None

    def _next_test_frame(self):
        if self._capture is not None:
            ok, frame = self._capture.read()
            if (not ok or frame is None) and self._video_path:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)   # loop the file
                ok, frame = self._capture.read()
            if ok and frame is not None:
                label = "TEST FEED - VIDEO" if self._video_path else "TEST FEED - WEBCAM"
                cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                return frame
        return self._synthetic_frame()

    def _synthetic_frame(self):
        """960x720 pattern: a horizon with a scrolling ground grid for the forward
        view, a scrolling top-down grid with a landing pad for the bird's-eye view."""
        t = time.time() - self._test_t0
        w, h = 960, 720
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if self._direction == DOWN:
            img[:] = (52, 58, 66)
            step = 80
            ox, oy = int((t * 60) % step), int((t * 35) % step)
            for x in range(-step + ox, w + step, step):
                cv2.line(img, (x, 0), (x, h), (90, 100, 112), 1)
            for y in range(-step + oy, h + step, step):
                cv2.line(img, (0, y), (w, y), (90, 100, 112), 1)
            cx, cy = int(w / 2 + 160 * math.cos(t * 0.5)), int(h / 2 + 100 * math.sin(t * 0.7))
            cv2.circle(img, (cx, cy), 120, (60, 140, 80), -1)
            cv2.circle(img, (cx, cy), 80, (40, 100, 60), -1)
            cv2.putText(img, "H", (cx - 28, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (230, 230, 230), 5)
            label = "TEST FEED - SYNTHETIC DOWNWARD VIEW"
        else:
            horizon = int(h * 0.45 + 12 * math.sin(t * 0.8))
            img[:horizon] = (190, 150, 90)       # sky (BGR)
            img[horizon:] = (48, 70, 60)         # ground
            # perspective ground lines
            for i in range(-6, 7):
                x_far = int(w / 2 + i * 60)
                x_near = int(w / 2 + i * 260)
                cv2.line(img, (x_far, horizon), (x_near, h), (70, 100, 85), 1)
            phase = (t * 1.5) % 1.0
            for k in range(1, 9):
                d = (k + phase) / 9.0
                y = int(horizon + (h - horizon) * d * d)
                cv2.line(img, (0, y), (w, y), (70, 100, 85), 1)
            # a "building" to give the feed something to look at
            bx = int(w * 0.68 + 30 * math.sin(t * 0.4))
            cv2.rectangle(img, (bx, horizon - 160), (bx + 140, horizon), (120, 120, 130), -1)
            cv2.rectangle(img, (bx + 20, horizon - 130), (bx + 60, horizon - 90), (200, 220, 240), -1)
            cv2.rectangle(img, (bx + 80, horizon - 130), (bx + 120, horizon - 90), (200, 220, 240), -1)
            label = "TEST FEED - SYNTHETIC FORWARD VIEW"
        cv2.putText(img, label, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, label, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        cv2.putText(img, time.strftime("%H:%M:%S"), (w - 150, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return img

    @staticmethod
    def _as_downward_camera(frame):
        """Mimic the Tello's downward sensor: 320x240, greyscale, slightly soft."""
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grey = cv2.resize(grey, DOWN_SIZE, interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(grey, (3, 3), 0)
        return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------ capture
    @Slot()
    def capture_photo(self):
        """Save the current frame as a JPEG in captures/"""
        if not self.is_streaming:
            self.logMessage.emit("Camera stream not active")
            return

        try:
            frame = self._last_frame
            if frame is None:
                self.logMessage.emit("No frame available for capture")
                return
            os.makedirs(CAPTURE_DIR, exist_ok=True)
            tag = "test_" if self._test_feed else ""
            filename = os.path.join(CAPTURE_DIR, f"drone_{tag}{self._direction}_{int(time.time())}.jpg")
            cv2.imwrite(filename, frame)
            self.logMessage.emit(f"Photo captured: {filename}")
        except Exception as e:
            self.logMessage.emit(f"Error capturing photo: {e}")
