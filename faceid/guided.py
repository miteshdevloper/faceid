"""Person-guided face detection for small and background faces.

The full-frame SCRFD pass is fast, but a face 30 px tall in a 1080p crowd is
close to its recall limit.  YOLOv5n finds the people; each person's head
region is cropped, magnified and passed through the same SCRFD detector.  The
guided faces are merged back into full-frame coordinates and deduplicated
against the faces the full pass already found.

Person detection is the expensive part, so its boxes are cached briefly and
refreshed at most once per ``interval`` seconds.  A non-blocking lock means a
busy frame uses the previous cache instead of stalling the recognition loop.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
from insightface.app.common import Face

from .person import Person, PersonDetector
from .strong import StrongFaceEngine, _iou_float


def _clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x0 = max(0, min(width - 1, int(x)))
    y0 = max(0, min(height - 1, int(y)))
    x1 = max(x0 + 1, min(width, int(x + w)))
    y1 = max(y0 + 1, min(height, int(y + h)))
    return x0, y0, x1 - x0, y1 - y0


def head_region(
    person: Person,
    width: int,
    height: int,
    head_ratio: float = 0.46,
    side_pad: float = 0.10,
) -> tuple[int, int, int, int]:
    """Return the head crop for a standing/upper-body person box.

    A person box clipped by the top of the frame is probably a close-up
    torso, so its head region is extended downwards instead of being lost
    above the image.
    """
    x, y, w, h = person.bbox()
    top_pad = int(round(h * 0.06))
    top = y - top_pad
    ratio = head_ratio
    if y <= 2:
        ratio = min(0.72, head_ratio + 0.20)
    bottom = y + int(round(h * ratio))
    pad_x = int(round(w * side_pad))
    return _clamp_box((x - pad_x, top, w + 2 * pad_x, bottom - top), width, height)


class GuidedFaceDetector:
    """Full-frame SCRFD plus per-person magnified head passes."""

    def __init__(
        self,
        engine: StrongFaceEngine,
        person_detector: PersonDetector | None = None,
        enabled: bool = True,
        interval: float = 0.75,
        person_max_side: int = 960,
        min_head_px: int = 56,
        head_ratio: float = 0.46,
    ) -> None:
        self.engine = engine
        self.person_detector = person_detector
        self.enabled = bool(enabled and person_detector is not None)
        self.interval = max(0.0, float(interval))
        self.person_max_side = max(320, int(person_max_side))
        self.min_head_px = max(24, int(min_head_px))
        self.head_ratio = min(0.8, max(0.25, float(head_ratio)))
        self._lock = threading.Lock()
        self._persons: list[Person] = []
        self._persons_at = 0.0
        self._last_stats = {"persons": 0, "guided_faces": 0, "guided_ms": 0.0}

    # ------------------------------------------------------------------ people
    def _refresh_persons(self, image: np.ndarray, now: float) -> list[Person]:
        if self.person_detector is None:
            return []
        if now - self._persons_at < self.interval:
            return self._persons
        if not self._lock.acquire(blocking=False):
            return self._persons
        try:
            if now - self._persons_at < self.interval:
                return self._persons
            h, w = image.shape[:2]
            scale = min(1.0, self.person_max_side / max(h, w))
            small = image
            if scale < 0.999:
                small = cv2.resize(
                    image,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            found = self.person_detector.detect(small)
            inv = 1.0 / max(scale, 1e-6)
            self._persons = [
                Person(
                    x=int(round(p.x * inv)),
                    y=int(round(p.y * inv)),
                    w=int(round(p.w * inv)),
                    h=int(round(p.h * inv)),
                    score=float(p.score),
                )
                for p in found
            ]
            self._persons_at = now
            return self._persons
        finally:
            self._lock.release()

    # ------------------------------------------------------------------ detect
    def detect(
        self,
        image: np.ndarray,
        crowd_tiles: bool = True,
        det_size: tuple[int, int] | None = None,
        person_guided: bool | None = None,
    ) -> list:
        use_guided = self.enabled if person_guided is None else bool(person_guided and self.enabled)
        t0 = time.perf_counter()
        faces = self.engine.detect(image, crowd_tiles=crowd_tiles, det_size=det_size)
        # The 320 px fast path is for live head guidance.  Only fall back to
        # YOLO there when SCRFD found nothing at all, so a normal close-up
        # webcam session does not pay the person-detector cost.
        fast_mode = det_size is not None and max(det_size) <= 320
        if fast_mode and faces:
            use_guided = False
        guided = 0
        persons: list[Person] = []
        if use_guided and image is not None and image.size:
            h, w = image.shape[:2]
            persons = self._refresh_persons(image, time.monotonic())
            guided_faces = self._guided_faces(image, faces, persons, det_size)
            guided = len(guided_faces)
            faces = self._merge(faces, guided_faces)
        self._last_stats = {
            "used": bool(use_guided),
            "persons": len(persons),
            "guided_faces": guided,
            "guided_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        return faces

    def stats(self) -> dict:
        return dict(self._last_stats)

    def _guided_faces(
        self,
        image: np.ndarray,
        full_faces: list,
        persons: list[Person],
        det_size: tuple[int, int] | None,
    ) -> list:
        h, w = image.shape[:2]
        guided: list = []
        # The head crop is already magnified, so a 320 canvas is enough even
        # when the full pass runs at 640.  This keeps each person near 22 ms
        # instead of the ~78 ms a native 640 pass costs.
        size = det_size or (320, 320)
        if max(size) > 320:
            size = (320, 320)
        for person in persons:
            x, y, pw, ph = head_region(person, w, h, self.head_ratio)
            if ph < self.min_head_px or pw < self.min_head_px:
                continue
            if self._covered(full_faces, x, y, pw, ph):
                continue
            crop = image[y:y + ph, x:x + pw]
            if crop.size == 0:
                continue
            for face in self.engine.detect(crop, crowd_tiles=False, det_size=size):
                box = np.asarray(face.bbox, dtype=np.float32)
                mapped = box + np.array([x, y, x, y], dtype=np.float32)
                fx1, fy1, fx2, fy2 = [float(v) for v in mapped]
                fw, fh = fx2 - fx1, fy2 - fy1
                cx, cy = (fx1 + fx2) * 0.5, (fy1 + fy2) * 0.5
                if not (x - 4 <= cx <= x + pw + 4 and y - 4 <= cy <= y + ph + 4):
                    continue
                if fh < 20 or fw < 12:
                    continue
                if fw > pw * 1.15 or fh > ph * 1.15:
                    continue
                kps = getattr(face, "kps", None)
                if kps is not None:
                    kps = np.asarray(kps, dtype=np.float32) + np.array([x, y], dtype=np.float32)
                guided.append(Face(
                    bbox=mapped,
                    kps=kps,
                    det_score=float(getattr(face, "det_score", 0.0)),
                ))
        return guided

    @staticmethod
    def _covered(faces: list, x: int, y: int, w: int, h: int) -> bool:
        """True when a full-pass face already sits inside this head crop."""
        for face in faces:
            bx = np.asarray(face.bbox, dtype=np.float32)
            fw, fh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
            cx, cy = float((bx[0] + bx[2]) * 0.5), float((bx[1] + bx[3]) * 0.5)
            if x <= cx <= x + w and y <= cy <= y + h and fh >= h * 0.45:
                return True
        return False

    @staticmethod
    def _merge(full_faces: list, guided_faces: list) -> list:
        merged = list(full_faces)
        for face in sorted(guided_faces, key=lambda f: float(getattr(f, "det_score", 0.0)), reverse=True):
            box = np.asarray(face.bbox, dtype=np.float32)
            duplicate = False
            for index, old in enumerate(merged):
                old_box = np.asarray(old.bbox, dtype=np.float32)
                if _iou_float(box, old_box) > 0.45:
                    if float(getattr(face, "det_score", 0.0)) > float(getattr(old, "det_score", 0.0)) + 0.02:
                        merged[index] = face
                    duplicate = True
                    break
            if not duplicate:
                merged.append(face)
        return sorted(
            merged,
            key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
            reverse=True,
        )
