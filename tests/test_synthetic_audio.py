"""Validate the actual PowerShell WAV writer without requiring speech components."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
import wave


@unittest.skipUnless(sys.platform == "win32", "Windows PowerShell WAV writer")
class SilenceWaveTests(unittest.TestCase):
    def test_pcm_header_duration_and_silent_samples(self):
        script=Path(__file__).resolve().parents[1]/"tools/write_silence.ps1"
        program=Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32/WindowsPowerShell/v1.0/powershell.exe"
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"silence.wav"
            result=subprocess.run([str(program),"-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass",
                                   "-File",str(script),"-OutputFile",str(path)],capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(path.stat().st_size,64044)
            with wave.open(str(path),"rb") as audio:
                self.assertEqual((audio.getnchannels(),audio.getsampwidth(),audio.getframerate(),audio.getnframes()),
                                 (1,2,16000,32000))
                self.assertEqual(audio.readframes(32000),b"\0"*64000)
