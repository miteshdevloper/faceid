"""SFace embeddings: 128-D, L2-normalised, ~1-3 ms/face on CPU."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detect import Face


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceEmbedder:
    """Wraps cv2.FaceRecognizerSF (SFace, ResNet-64 backbone, 128-D output).

    Images are aligned with the detector's 5 landmarks before embedding, which
    is what makes a 37 MB model reach ~99.6% on LFW.
    """

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self._sf = cv2.FaceRecognizerSF.create(self.model_path, "")

    @property
    def dim(self) -> int:
        return 128

    def align(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        return self._sf.alignCrop(image_bgr, face.as_row())

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        return self.embed_aligned(self.align(image_bgr, face))

    def embed_aligned(self, aligned_bgr: np.ndarray) -> np.ndarray:
        feat = self._sf.feature(aligned_bgr)
        return l2_normalize(np.asarray(feat, dtype=np.float32))

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity (features are normalised, so it is a dot product)."""
        return float(np.dot(l2_normalize(a), l2_normalize(b)))
