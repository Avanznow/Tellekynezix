"""Deterministic delivery-session timing, event accounting and export checks."""
import csv
import json
import math
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QApplication
from robot_services.camera_evaluation import CameraDeliverySession,CameraEvaluationRecorder


class Clock:
    def __init__(self):self.now=0.0
    def __call__(self):return self.now


class DeliverySessionTests(unittest.TestCase):
    def setUp(self):
        self.clock=Clock()
        self.session=CameraDeliverySession({"source":"synthetic"},clock=self.clock,duration=300)

    def test_invalid_durations(self):
        for value in (0,-1,True,math.nan,math.inf):
            with self.assertRaises(ValueError):CameraDeliverySession({},duration=value)

    def test_frame_counts_dimensions_and_exact_deadline(self):
        for n in range(1,11):
            self.clock.now=n*.2;self.session.frame(320,240,"synthetic")
        self.clock.now=301;self.session.tick()
        result=self.session.summary()
        self.assertFalse(self.session.recording)
        self.assertEqual(result["observed_seconds"],300)
        self.assertEqual(result["delivered_frames"],10)
        self.assertEqual(result["finish_reason"],"duration_reached")
        self.assertEqual(result["last_dimensions"],dict(width=320,height=240))
        self.session.frame(640,480,"synthetic")
        self.assertEqual(self.session.frames,10)

    def test_active_stall_is_counted_once_and_closed_on_next_frame(self):
        self.session.frame(320,240,"synthetic")
        self.clock.now=1;self.session.tick();self.assertEqual(self.session.gaps,0)
        self.clock.now=1.1;self.session.tick()
        self.clock.now=2;self.session.tick();self.assertEqual(self.session.gaps,1)
        self.clock.now=2.5;self.session.frame(320,240,"synthetic")
        self.assertEqual(self.session.max_gap,2.5)
        self.assertIn("delivery_gap_ended",[r["event"] for r in self.session.events])

    def test_tail_stall_is_recorded_without_another_frame(self):
        self.clock.now=3;self.session.finish()
        self.assertEqual(self.session.gaps,1)
        self.assertEqual(self.session.max_gap,3)

    def test_deliberate_stop_is_inactive_time_not_a_freeze(self):
        self.clock.now=.2;self.session.frame(320,240,"synthetic")
        self.clock.now=.4;self.session.event("stream_stopped")
        self.clock.now=10;self.session.tick()
        self.assertEqual(self.session.gaps,0)
        self.session.event("stream_started")
        self.clock.now=10.2;self.session.frame(320,240,"synthetic")
        self.clock.now=10.4;self.session.finish()
        self.assertAlmostEqual(self.session.summary()["preview_inactive_seconds"],9.6)

    def test_error_capture_source_changes_and_bounded_events(self):
        self.session.event("stream_error","lost connection")
        self.session.event("capture_saved","frame.png")
        self.session.frame(320,240,"nao-camera-0")
        self.assertTrue(self.session.summary()["mixed_sources"])
        self.assertEqual(self.session.errors,1)
        self.assertEqual(self.session.captures,1)
        self.session.MAX_EVENTS=5
        for _ in range(10):self.session.event("capture_failed")
        self.assertLessEqual(len(self.session.events),5)
        self.assertGreater(self.session.events_dropped,0)


class RecorderExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        self.clock=Clock();self.recorder=CameraEvaluationRecorder(clock=self.clock,duration=3)
        self.addCleanup(self.recorder.finish)

    def test_export_writes_only_metadata_and_csv_without_overwriting(self):
        self.assertTrue(self.recorder.begin({"source":"synthetic"}))
        self.recorder.frame(320,240,"synthetic")
        self.clock.now=3;self.recorder._tick()
        self.assertTrue(self.recorder.hasReport)
        self.assertFalse(self.recorder.begin({"source":"synthetic"}))
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(self.recorder.exportTo(QUrl.fromLocalFile(folder)))
            first=next(Path(folder).iterdir())
            self.assertEqual({p.name for p in first.iterdir()},{"summary.json","events.csv"})
            report=json.loads((first/"summary.json").read_text())
            self.assertEqual(report["observed_seconds"],3)
            self.assertFalse(report["pixel_data_recorded"])
            with (first/"events.csv").open(encoding="utf-8") as file:
                rows=list(csv.DictReader(file))
            self.assertEqual(rows[-1]["event"],"session_finished")
            self.assertTrue(self.recorder.exportTo(QUrl.fromLocalFile(folder)))
            self.assertEqual(len(list(Path(folder).iterdir())),2)
            self.assertTrue(self.recorder.begin({"source":"synthetic"}))

    def test_manual_end_and_failed_export_preserve_report(self):
        self.recorder.begin({"source":"synthetic"})
        self.clock.now=1;self.recorder.finish()
        self.assertEqual(self.recorder._session.finish_reason,"manual")
        self.assertFalse(self.recorder.exportTo(QUrl("https://example.com")))
        self.assertTrue(self.recorder.hasReport)
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(self.recorder.exportTo(QUrl.fromLocalFile(folder)))
