"""Low-latency RTSP reader and overlay drawing for CCTV mode."""

from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np

from .detect import Face
from .fusion import FusedMatch
from .person import Person


def open_rtsp(url: str, fast: bool = True) -> cv2.VideoCapture:
    options = [
        "rtsp_transport;udp" if fast else "rtsp_transport;tcp",
        "fflags;nobuffer",
        "flags;low_delay",
        "reorder_queue_size;0",
    ]
    options += (
        ["max_delay;0", "probesize;32768", "analyzeduration;0", "timeout;2000000"]
        if fast
        else ["max_delay;500000", "timeout;5000000"]
    )
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(options)
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    for name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
        prop = getattr(cv2, name, None)
        if prop is not None:
            cap.set(prop, 5000)
    return cap


class RTSPReader(threading.Thread):
    """Keeps only the newest decoded frame so the pipeline never queues up."""

    def __init__(self, url: str, fast: bool = True) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.fast = fast
        self.connected = False
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self._frame

    def age_ms(self) -> float | None:
        with self._lock:
            if self._frame is None:
                return None
            return (time.perf_counter() - self._stamp) * 1000.0

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        delay = 1.0
        while not self._stop_event.is_set():
            cap = open_rtsp(self.url, self.fast)
            if not cap.isOpened():
                cap.release()
            else:
                self.connected = True
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    with self._lock:
                        self._frame = frame
                        self._stamp = time.perf_counter()
                cap.release()
                self.connected = False
                with self._lock:
                    self._frame = None
                    self._stamp = 0.0
            if self._stop_event.is_set():
                break
            self._stop_event.wait(delay)
            delay = min(delay * 1.5, 10.0)


def draw_overlay(
    frame: np.ndarray,
    people: list[Person] | list[Face],
    faces: list[Face] | Match | None,
    match: FusedMatch | Match | None = None,
) -> np.ndarray:
    # Face-only attendance calls this as draw_overlay(frame, faces, match).
    # Keep the four-argument form compatible with the older body overlay.
    if match is None:
        match = faces
        faces = people
        people = []
    out = frame.copy()
    for person in people:
        x, y, w, h = person.bbox()
        color = (80, 180, 80)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            out, f"PERSON {person.score:.2f}", (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
    for face in faces:
        x, y, w, h = face.bbox()
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 180, 60), 2)

    if match is not None:
        label = match.identity or "UNKNOWN"
        color = (80, 220, 120) if match.known else (80, 80, 240)
        fscore = match.face.score if match.face else 0.0
        bscore = match.body.score if match.body else 0.0
        detail = (
            f"{label}  {match.score:.2f}  "
            f"f={fscore:.2f}/{match.face_quality:.1f} "
            f"b={bscore:.2f}/{match.body_quality:.1f} "
            f"n={match.evidence}"
        )
        cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 620), 40), (15, 18, 24), -1)
        cv2.putText(out, detail[:92], (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        bar_x, bar_y, bar_w = 12, 46, min(300, out.shape[1] - 24)
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + 6), (40, 48, 60), -1)
        cv2.rectangle(
            out,
            (bar_x, bar_y),
            (bar_x + int(bar_w * max(0.0, min(1.0, match.score))), bar_y + 6),
            color,
            -1,
        )
    return out
