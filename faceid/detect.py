"""Ultra-light face detection with YuNet (232 KB, ~1-2 ms/face on CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# YuNet emits: x, y, w, h, 5 landmark pairs (10 values), score  -> 15 floats
_ROW_LEN = 15


@dataclass
class Face:
    """One detected face in image coordinates."""

    x: float
    y: float
    w: float
    h: float
    landmarks: np.ndarray  # (5, 2) float32: right eye, left eye, nose, right mouth, left mouth
    score: float

    def as_row(self) -> np.ndarray:
        """15-value row expected by SFace: bbox + 5 landmarks + score, shape (1, 15)."""
        row = np.concatenate(
            [
                np.array([self.x, self.y, self.w, self.h], dtype=np.float32),
                self.landmarks.reshape(-1).astype(np.float32),
                np.array([self.score], dtype=np.float32),
            ]
        )
        return row.reshape(1, _ROW_LEN)

    def bbox(self) -> tuple[int, int, int, int]:
        return (
            int(round(self.x)),
            int(round(self.y)),
            int(round(self.w)),
            int(round(self.h)),
        )

    @property
    def area(self) -> float:
        return float(self.w * self.h)


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN with safe scaling."""

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        max_side: int = 1024,
    ) -> None:
        self.model_path = str(model_path)
        self.score_threshold = float(score_threshold)
        self.max_side = int(max_side)
        self._det = cv2.FaceDetectorYN.create(
            self.model_path,
            "",
            (320, 320),
            self.score_threshold,
            float(nms_threshold),
            int(top_k),
        )

    def detect(self, image_bgr: np.ndarray, max_side: int | None = None) -> list[Face]:
        """Return all faces, largest first. Large inputs are downscaled for speed."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        limit = self.max_side if max_side is None else int(max_side)
        scale = 1.0
        img = image_bgr
        if limit and max(h, w) > limit:
            scale = limit / float(max(h, w))
            img = cv2.resize(
                image_bgr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        ih, iw = img.shape[:2]
        self._det.setInputSize((iw, ih))
        _, raw = self._det.detect(img)
        if raw is None or len(raw) == 0:
            return []

        faces: list[Face] = []
        for row in raw:
            row = np.asarray(row, dtype=np.float32).copy()
            if scale != 1.0:
                row[:14] /= scale
            faces.append(
                Face(
                    x=float(row[0]),
                    y=float(row[1]),
                    w=float(row[2]),
                    h=float(row[3]),
                    landmarks=row[4:14].reshape(5, 2).copy(),
                    score=float(row[14]),
                )
            )
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    def detect_largest(self, image_bgr: np.ndarray) -> Face | None:
        faces = self.detect(image_bgr)
        return faces[0] if faces else None
