"""Full-body detection (YOLOv5n) and person re-identification (OSNet).

YOLOv5n is the only model besides SCRFD/ArcFace that runs every guided
frame, so it goes through ONNX Runtime too and uses the same GPU provider
as the face models.  On a small i5 that moves ~70 ms/frame off the CPU.
OSNet stays on CPU: it is tiny, and VRAM is better spent on faces.

A pure-OpenCV DNN path is kept as a fallback when ONNX Runtime cannot load
the model at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import gpu
from .embed import l2_normalize

YOLO_INPUT = 640
REID_SIZE = (128, 256)  # width, height expected by OSNet
REID_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
REID_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Person:
    x: int
    y: int
    w: int
    h: int
    score: float

    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def area(self) -> int:
        return int(self.w * self.h)


class PersonDetector:
    """YOLOv5n, class 0 (person) only, on the same GPU as the face models."""

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.45,
        nms: float = 0.45,
        providers: list | None = None,
        threads: int = 4,
    ):
        self.model_path = str(model_path)
        self.score_threshold = float(score_threshold)
        self.nms = float(nms)
        self._sess = None
        self._net = None
        self._input = "images"
        try:
            self._sess = ort.InferenceSession(
                self.model_path,
                providers=providers or ["CPUExecutionProvider"],
                sess_options=gpu.session_options(threads),
            )
            self._input = self._sess.get_inputs()[0].name
        except Exception:
            # Extremely defensive: keep crowd guidance working even if the
            # GPU provider cannot create this session.
            self._sess = None
            self._net = cv2.dnn.readNetFromONNX(self.model_path)

    @property
    def provider(self) -> str:
        if self._sess is None:
            return "opencv-dnn"
        return self._sess.get_providers()[0]

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = img.shape[:2]
        r = min(YOLO_INPUT / h, YOLO_INPUT / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (YOLO_INPUT - nw) / 2.0, (YOLO_INPUT - nh) / 2.0
        canvas = np.full((YOLO_INPUT, YOLO_INPUT, 3), 114, np.uint8)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x, y = int(round(dw)), int(round(dh))
        canvas[y : y + nh, x : x + nw] = resized
        return canvas, r, dw, dh

    def detect(self, img: np.ndarray) -> list[Person]:
        if img is None or img.size == 0:
            return []
        canvas, r, dw, dh = self._letterbox(img)
        if self._sess is not None:
            # Matches cv2.dnn.blobFromImage(canvas, 1/255, swapRB=True).
            blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
            blob /= 255.0
            raw = self._sess.run(None, {self._input: blob[None, ...]})[0][0]
        else:
            blob = cv2.dnn.blobFromImage(
                canvas, 1.0 / 255.0, (YOLO_INPUT, YOLO_INPUT), swapRB=True, crop=False
            )
            self._net.setInput(blob)
            raw = self._net.forward()[0]  # (25200, 85)

        keep = raw[:, 4] >= self.score_threshold
        rows = raw[keep]
        if rows.size == 0:
            return []
        cls = np.argmax(rows[:, 5:], axis=1)
        rows = rows[cls == 0]  # COCO person
        if rows.size == 0:
            return []

        boxes, scores = [], []
        ih, iw = img.shape[:2]
        for row in rows:
            cx, cy, bw, bh = row[:4]
            x = (cx - bw / 2 - dw) / r
            y = (cy - bh / 2 - dh) / r
            bw, bh = bw / r, bh / r
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(iw, int(round(x + bw))), min(ih, int(round(y + bh)))
            if x1 <= x0 or y1 <= y0:
                continue
            boxes.append([x0, y0, x1 - x0, y1 - y0])
            scores.append(float(row[4]))

        if not boxes:
            return []
        picked = cv2.dnn.NMSBoxes(boxes, scores, self.score_threshold, self.nms)
        if len(picked) == 0:
            return []
        return [
            Person(*boxes[int(i)], score=scores[int(i)])
            for i in np.asarray(picked).reshape(-1)
        ]


class PersonEmbedder:
    """OSNet x0.25 -> 512-D L2-normalised embedding."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self._sess = ort.InferenceSession(
            self.model_path,
            providers=["CPUExecutionProvider"],
            sess_options=ort.SessionOptions(),
        )
        self.dim = 512

    def embed(self, img: np.ndarray, person: Person, pad: float = 0.06) -> np.ndarray:
        ph, pw = img.shape[:2]
        x, y, w, box_h = person.bbox()
        dx, dy = int(round(w * pad)), int(round(box_h * pad))
        x0, y0 = max(0, x - dx), max(0, y - dy)
        x1, y1 = min(pw, x + w + dx), min(ph, y + box_h + dy)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            crop = img[max(0, y) : min(ph, y + box_h), max(0, x) : min(pw, x + w)]
        if crop.size == 0:
            return np.zeros(self.dim, np.float32)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, REID_SIZE, interpolation=cv2.INTER_AREA)
        blob = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = (blob - REID_MEAN[:, None, None]) / REID_STD[:, None, None]
        feat = self._sess.run(None, {"input": blob[None, ...]})[0][0]
        return l2_normalize(np.asarray(feat, np.float32))
