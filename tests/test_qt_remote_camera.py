"""Qt receives synthetic frames over actual TCP; no webcam or robot activation."""
import asyncio
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import time
import unittest
from threading import Thread

from PySide6.QtCore import QUrl, QObject, QMetaObject
from PySide6.QtQuick import QQuickView
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from robot_services.camera_stream import camera_server
from robot_services.qt_camera_preview import CameraPreviewController


class QtRemoteCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.loop = asyncio.new_event_loop()
        self.thread = Thread(target=self.loop.run_forever, daemon=True); self.thread.start()
        self.context = camera_server(port=0, fps=15)
        self.server = asyncio.run_coroutine_threadsafe(self.context.__aenter__(), self.loop).result(3)
        self.port = self.server.sockets[0].getsockname()[1]
        self.controller = CameraPreviewController()
        self.view = QQuickView()
        self.view.setInitialProperties({"cameraController": self.controller})
        self.view.setSource(QUrl.fromLocalFile(str(Path(__file__).resolve().parents[1] /
                                    "NA06_Manual_Control/camera_view/CameraPreview.qml")))
        self.assertEqual(self.view.status(), QQuickView.Ready, self.view.errors())
        self.controller.chooseSource("remote")
        self.assertTrue(self.controller.configureRemote("127.0.0.1", self.port))

    def tearDown(self):
        self.controller.stop()
        self.view.setSource(QUrl()); self.app.processEvents()
        if self.context:
            asyncio.run_coroutine_threadsafe(self.context.__aexit__(None,None,None), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop); self.thread.join(3); self.loop.close()

    def wait(self, predicate):
        deadline = time.monotonic()+5
        while time.monotonic()<deadline:
            self.app.processEvents(); QTest.qWait(10)
            if predicate(): return
        self.fail("Qt remote camera timed out")

    def test_remote_frames_capture_stop_restart_and_source_switch(self):
        self.controller.start(); self.wait(lambda:self.controller.hasFrame)
        self.assertIn("Synthetic", self.controller.sourceLabel)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"remote.png"
            self.assertTrue(self.controller.capture(QUrl.fromLocalFile(str(path))))
            self.assertTrue(path.exists())
        self.controller.stop()
        self.assertFalse(self.controller.hasFrame)
        QTest.qWait(150);self.app.processEvents()
        self.controller.start();self.wait(lambda:self.controller.hasFrame)
        self.controller.chooseSource("webcam")
        self.assertFalse(self.controller.active)
        self.assertFalse(self.controller.hasFrame)

    def test_server_loss_clears_preview_without_automatic_restart(self):
        self.controller.start(); self.wait(lambda:self.controller.hasFrame)
        self.controller.startEvaluation()
        self.assertTrue(self.controller.evaluation.recording)
        asyncio.run_coroutine_threadsafe(self.context.__aexit__(None,None,None), self.loop).result(5)
        self.context = None
        self.wait(lambda:not self.controller.active)
        self.assertFalse(self.controller.hasFrame)
        self.assertIn("Remote camera", self.controller.status)
        self.assertTrue(self.controller.evaluation.recording)
        self.assertEqual(self.controller.evaluation._session.errors,1)
        self.controller.evaluation.finish()

    def test_remote_settings_validation(self):
        self.assertFalse(self.controller.configureRemote("http://invalid", 8766))
        self.assertFalse(self.controller.configureRemote("127.0.0.1", 0))
        self.controller.start();self.wait(lambda:self.controller.hasFrame)
        self.assertFalse(self.controller.configureRemote("other", 8766))

    def test_oversized_remote_header_is_rejected_and_preview_cleared(self):
        async def bad(reader, writer):
            await reader.readline()
            writer.write(b"\xff\xff\xff\xff"); await writer.drain()
            await reader.read()
            writer.close(); await writer.wait_closed()
        server = asyncio.run_coroutine_threadsafe(asyncio.start_server(bad, "127.0.0.1", 0), self.loop).result(3)
        try:
            self.controller.configureRemote("127.0.0.1", server.sockets[0].getsockname()[1])
            self.controller.start()
            self.wait(lambda:not self.controller.active)
            self.assertFalse(self.controller.hasFrame)
            self.assertIn("header exceeds", self.controller.status)
        finally:
            self.loop.call_soon_threadsafe(server.close)
            asyncio.run_coroutine_threadsafe(server.wait_closed(), self.loop).result(3)

    def test_five_rapid_restarts_release_previous_connection(self):
        # Match the evaluator's default five-frame/s service and 300 ms pause.
        asyncio.run_coroutine_threadsafe(self.context.__aexit__(None,None,None),self.loop).result(5)
        self.context=camera_server(port=0,fps=5)
        server=asyncio.run_coroutine_threadsafe(self.context.__aenter__(),self.loop).result(3)
        self.controller.configureRemote("127.0.0.1",server.sockets[0].getsockname()[1])
        self.controller.start();self.wait(lambda:self.controller.hasFrame)
        for _ in range(5):
            self.controller.stop()
            QTest.qWait(300);self.app.processEvents()
            self.controller.start();self.wait(lambda:self.controller.hasFrame)
            self.assertTrue(self.controller.active)

    def test_evaluation_records_remote_frames_capture_stop_and_export(self):
        self.controller.startEvaluation()
        self.assertFalse(self.controller.evaluation.recording)
        self.controller.start();self.wait(lambda:self.controller.hasFrame)
        recorder=self.controller.evaluation
        recorder._duration=1.5
        self.view.rootObject().findChild(QObject,"naoPreviewSource").setProperty("currentIndex",2)
        self.app.processEvents()
        button=self.view.rootObject().findChild(QObject,"naoCameraEvaluateButton")
        self.assertTrue(button.property("enabled"))
        QMetaObject.invokeMethod(button,"clicked")
        self.assertTrue(recorder.recording)
        self.wait(lambda:recorder._session.frames>0)
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(self.controller.capture(QUrl.fromLocalFile(str(Path(folder)/"capture.png"))))
            self.controller.stop()
            self.assertTrue(recorder.recording)
            QTest.qWait(300);self.app.processEvents()
            self.controller.start();self.wait(lambda:self.controller.hasFrame)
            self.wait(lambda:recorder.hasReport)
            result=recorder._session.summary()
            self.assertEqual(result["captures_saved"],1)
            self.assertGreater(result["delivered_frames"],0)
            self.assertGreaterEqual(result["stream_stop_events"],1)
            self.assertIn("synthetic",result["sources_seen"])
            self.assertFalse(result["pixel_data_recorded"])
            self.assertTrue(recorder.exportTo(QUrl.fromLocalFile(folder)))
