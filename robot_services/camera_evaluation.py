"""Camera delivery statistics only; never retains pixel or audio data."""
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import math
import time
import uuid

from PySide6.QtCore import QObject, Property, QTimer, QUrl, Signal, Slot


class CameraDeliverySession:
    """Monotonic, bounded-duration observation. Explicit stops are counted separately."""
    MAX_EVENTS = 10000

    def __init__(self, metadata, *, duration=300.0, clock=time.monotonic):
        if isinstance(duration,bool) or not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive and finite")
        self.clock = clock
        self.started = clock()
        self.started_utc = datetime.now(timezone.utc)
        self.duration = duration
        self.metadata = dict(metadata)
        self.recording = True
        self.elapsed = 0.0
        self.frames = 0
        self.width = self.height = 0
        self.source = str(metadata.get("source", "unknown"))
        self.sources = {self.source}
        self.preview_active = True
        self.last_frame = 0.0
        self.gap_open = False
        self.gaps = self.errors = self.stops = self.starts = self.captures = 0
        self.max_gap = self.inactive_seconds = 0.0
        self.inactive_since = None
        self.events = []
        self.events_dropped = 0
        self.last_sample = 0.0
        self.finish_reason = None
        self._event("session_started", "GUI delivery observation; no image/audio recording")

    def _event(self, event, detail=""):
        if len(self.events) >= self.MAX_EVENTS:
            self.events_dropped += 1
            return
        self.events.append(dict(elapsed_s=round(self.elapsed, 6),event=event,source=self.source,
            width=self.width,height=self.height,total_frames=self.frames,detail=detail))

    def _advance(self):
        self.elapsed = min(self.duration, max(0.0, self.clock()-self.started))
        if self.preview_active and self.last_frame is not None:
            gap = self.elapsed-self.last_frame
            if gap > 1.0 and not self.gap_open:
                self.gap_open = True
                self.gaps += 1
                self._event("delivery_gap_started", "No new delivered frame for more than one second")

    def tick(self):
        if not self.recording:
            return
        self._advance()
        if self.elapsed-self.last_sample >= 1:
            self.last_sample = self.elapsed
            self._event("sample")
        if self.elapsed >= self.duration:
            self.finish("duration_reached")

    def _close_gap(self):
        if self.preview_active and self.last_frame is not None:
            gap = max(0.0, self.elapsed-self.last_frame)
            self.max_gap = max(self.max_gap, gap)
            if self.gap_open:
                self._event("delivery_gap_ended", f"active interval without a frame: {gap:.6f}s")
        self.gap_open = False

    def frame(self, width, height, source):
        if not self.recording:
            return
        self.tick()
        if not self.recording:
            return
        self._close_gap()
        self.last_frame = self.elapsed
        self.frames += 1
        if (width,height,source) != (self.width,self.height,self.source):
            self.width,self.height,self.source = width,height,source
            self.sources.add(source)
            self._event("frame_format_or_source")

    def event(self, event, detail=""):
        if not self.recording:
            return
        self.tick()
        if not self.recording:
            return
        if event == "stream_stopped":
            self.stops += 1
            self._close_gap()
            if self.preview_active:
                self.inactive_since = self.elapsed
            self.preview_active = False
            self.last_frame = None
        elif event == "stream_started":
            self.starts += 1
            if self.inactive_since is not None:
                self.inactive_seconds += self.elapsed-self.inactive_since
            self.inactive_since = None
            self.preview_active = True
            self.last_frame = self.elapsed
        elif event == "stream_error":
            self.errors += 1
        elif event == "capture_saved":
            self.captures += 1
        self._event(event,detail)

    def finish(self, reason="manual"):
        if not self.recording:
            return
        self._advance()
        self._close_gap()
        if self.inactive_since is not None:
            self.inactive_seconds += self.elapsed-self.inactive_since
            self.inactive_since = None
        self.finish_reason = reason
        self.recording = False
        self._event("session_finished",reason)

    def summary(self):
        inactive = self.inactive_seconds
        if self.inactive_since is not None:
            inactive += self.elapsed-self.inactive_since
        active = max(0.0,self.elapsed-inactive)
        return dict(schema_version=1,measurement="GUI frame delivery; not camera-to-screen latency",
            metadata=self.metadata,started_at_utc=self.started_utc.isoformat(),
            ended_at_utc=(self.started_utc+timedelta(seconds=self.elapsed)).isoformat(),
            planned_seconds=self.duration,observed_seconds=round(self.elapsed,6),
            finish_reason=self.finish_reason,recording=self.recording,delivered_frames=self.frames,
            overall_delivery_fps=self.frames/self.elapsed if self.elapsed else 0,
            active_preview_delivery_fps=self.frames/active if active else 0,
            preview_inactive_seconds=round(inactive,6),sources_seen=sorted(self.sources),
            mixed_sources=len(self.sources)>1,last_dimensions=dict(width=self.width,height=self.height),
            active_delivery_gaps_over_1s=self.gaps,max_active_no_frame_interval_s=round(self.max_gap,6),
            stream_start_events=self.starts,stream_stop_events=self.stops,stream_errors=self.errors,
            captures_saved=self.captures,event_rows=len(self.events),events_dropped=self.events_dropped,
            pixel_data_recorded=False,audio_recorded=False,physical_compatibility_verified=False)


class CameraEvaluationRecorder(QObject):
    changed = Signal()
    logMessage = Signal(str)

    def __init__(self, parent=None, *, clock=time.monotonic, duration=300):
        super().__init__(parent)
        self._clock,self._duration = clock,duration
        self._session = None
        self._exported = False
        self._status = "Camera evaluation: five minutes of delivery statistics."
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)

    @Property(bool, notify=changed)
    def recording(self):
        return self._session is not None and self._session.recording

    @Property(bool, notify=changed)
    def hasReport(self):
        return self._session is not None and not self._session.recording

    @Property(str, notify=changed)
    def status(self):
        if self.recording:
            return f"Evaluating camera: {self._session.elapsed:.0f}/{self._duration:.0f}s, {self._session.frames} frames"
        return self._status

    def begin(self, metadata):
        if self.recording:
            return False
        if self.hasReport and not self._exported:
            self._status = "Export the existing report before starting another evaluation."
            self.changed.emit()
            return False
        self._session = CameraDeliverySession(metadata,duration=self._duration,clock=self._clock)
        self._exported = False
        self._timer.start()
        self.logMessage.emit("Camera delivery evaluation started; statistics only.")
        self.changed.emit()
        return True

    def frame(self,width,height,source):
        if self.recording:
            self._session.frame(width,height,source)
            self._tick()

    def record_event(self,event,detail=""):
        if self.recording:
            self._session.event(event,detail)
            self._tick()

    def _tick(self):
        if self._session is None:
            return
        was_running = self._timer.isActive()
        self._session.tick()
        if not self.recording:
            self._timer.stop()
            if was_running:
                self._status = ("Camera evaluation complete. Export the report." if self._session.finish_reason == "duration_reached"
                                else "Camera evaluation ended early. Export the report.")
                self.logMessage.emit(self._status)
        self.changed.emit()

    @Slot()
    def finish(self):
        if self.recording:
            self._session.finish("manual")
            self._tick()

    @Slot(QUrl, result=bool)
    def exportTo(self,url):
        if not self.hasReport:
            return False
        try:
            if not url.isLocalFile() or not Path(url.toLocalFile()).is_dir():
                raise ValueError("Choose an existing local folder")
            name = "camera-evaluation-"+self._session.started_utc.strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
            folder = Path(url.toLocalFile())/name
            folder.mkdir(exist_ok=False)
            (folder/"summary.json").write_text(json.dumps(self._session.summary(),indent=2,allow_nan=False)+"\n",encoding="utf-8")
            with (folder/"events.csv").open("w",newline="",encoding="utf-8") as file:
                fields=["elapsed_s","event","source","width","height","total_frames","detail"]
                writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows(self._session.events)
            self._exported = True
            self._status = "Camera evaluation exported to " + str(folder)
            self.logMessage.emit(self._status)
            self.changed.emit()
            return True
        except (OSError,ValueError) as exc:
            self._status = "Export failed: " + str(exc)
            self.changed.emit()
            return False
