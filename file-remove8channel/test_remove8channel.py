"""
Tests for remove8channel.py

Author: Usama Hashmi
Run: python -m unittest test_remove8channel.py -v
"""
import contextlib
import io
import os
import tempfile
import unittest

import remove8channel as r8


def quiet_remover(*args, **kwargs):
    """Run file_remover without its console report, so the test output stays readable."""
    with contextlib.redirect_stdout(io.StringIO()):
        return r8.file_remover(*args, **kwargs)


def gui_file(path, channels):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("%OpenBCI Raw EEG Data\n")
        f.write(f"%Number of channels = {channels}\n%Sample Rate = 125 Hz\n")
        f.write("Sample Index, " + ", ".join(f"EXG Channel {i}" for i in range(channels)) + "\n")
        f.write("0, " + ", ".join("1.0" for _ in range(channels)) + "\n")


def csv_export(path, channels):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("Sample Index," + ",".join(f"EXG Channel {i}" for i in range(channels)) + "\n")
        f.write("0," + ",".join("1.0" for _ in range(channels)) + "\n")


class Remove8ChannelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = os.path.join(self.tmp.name, "data")
        gui_file(os.path.join(self.data, "forward", "f16.txt"), 16)
        gui_file(os.path.join(self.data, "forward", "deep", "nested", "f8.txt"), 8)
        gui_file(os.path.join(self.data, "left", "l8.txt"), 8)
        csv_export(os.path.join(self.data, "right", "r8.csv"), 8)
        csv_export(os.path.join(self.data, "right", "r16.csv"), 16)
        os.makedirs(os.path.join(self.data, "notes"))
        with open(os.path.join(self.data, "notes", "readme.txt"), "w") as f:
            f.write("session notes\n")                      # no channel info
        with open(os.path.join(self.data, "photo.png"), "wb") as f:
            f.write(b"\x89PNG %Number of channels = 8")    # not a recording type

    def tearDown(self):
        self.tmp.cleanup()

    def exists(self, *parts):
        return os.path.exists(os.path.join(self.data, *parts))

    def test_channel_count_detection(self):
        self.assertEqual(r8.channel_count(os.path.join(self.data, "forward", "f16.txt")), 16)
        self.assertEqual(r8.channel_count(os.path.join(self.data, "left", "l8.txt")), 8)
        self.assertEqual(r8.channel_count(os.path.join(self.data, "right", "r8.csv")), 8)
        self.assertIsNone(r8.channel_count(os.path.join(self.data, "notes", "readme.txt")))

    def test_removes_8_channel_recursively_and_keeps_16(self):
        result = quiet_remover(self.data)
        self.assertEqual(len(result["removed"]), 3)
        self.assertFalse(self.exists("forward", "deep", "nested", "f8.txt"))
        self.assertFalse(self.exists("left", "l8.txt"))
        self.assertFalse(self.exists("right", "r8.csv"))
        self.assertTrue(self.exists("forward", "f16.txt"))
        self.assertTrue(self.exists("right", "r16.csv"))

    def test_other_files_untouched(self):
        quiet_remover(self.data)
        self.assertTrue(self.exists("photo.png"))
        self.assertTrue(self.exists("notes", "readme.txt"))

    def test_quarantine_keeps_layout_and_report_is_outside_dataset(self):
        result = quiet_remover(self.data)
        q = result["quarantine"]
        self.assertFalse(q.startswith(self.data + os.sep))
        self.assertTrue(os.path.exists(os.path.join(q, "forward", "deep", "nested", "f8.txt")))
        self.assertTrue(result["report"].startswith(q))
        with open(result["report"]) as fh:
            report = fh.read()
        self.assertIn("8-channel recordings removed: 3", report)
        self.assertIn(os.path.join("notes", "readme.txt"), report)   # unknown listed for review

    def test_dry_run_changes_nothing(self):
        result = quiet_remover(self.data, dry_run=True)
        self.assertEqual(len(result["eight_channel"]), 3)
        self.assertEqual(result["removed"], [])
        self.assertTrue(self.exists("left", "l8.txt"))
        self.assertEqual(os.listdir(self.tmp.name), ["data"])

    def test_permanent_delete(self):
        result = quiet_remover(self.data, delete=True)
        self.assertIsNone(result["quarantine"])
        self.assertFalse(self.exists("left", "l8.txt"))

    def test_running_twice_finds_nothing_new(self):
        quiet_remover(self.data)
        second = quiet_remover(self.data)
        self.assertEqual(second["removed"], [])


if __name__ == "__main__":
    unittest.main()
