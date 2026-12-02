"""High-accuracy InsightFace engine and FAISS gallery.

This module is deliberately separate from the small YuNet/SFace path.  The
buffalo_l pack uses SCRFD-10G + ArcFace R50 (512-D) and is intended for
non-commercial research use under the upstream InsightFace model license.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import faiss
import numpy as np
from insightface.app.common import Face

from . import gpu


class StrongFaceEngine:
    """All-angle multi-face detector and ArcFace embedder."""

    def __init__(
        self,
        det_size: tuple[int, int] = (640, 640),
        crowd_tiles: bool = True,
        model: str = "buffalo_l",
        gpu_mode: str = "auto",
        fp16: bool = True,
        device_id: int = 0,
        workspace_mb: int = 768,
        threads: int = 4,
    ) -> None:
        self.model = str(model or "buffalo_l")
        self.gpu_mode = (gpu_mode or "auto").strip().lower()
        self.fp16 = bool(fp16)
        self.device_id = int(device_id)
        self.workspace_mb = int(workspace_mb)
        self.threads = max(1, int(threads))
        gpu.limit_cpu_threads(self.threads)
        self.app, self.providers, self.provider_info = self._load(det_size)
        self.det_size = det_size
        self.crowd_tiles = crowd_tiles

    def _load(self, det_size: tuple[int, int]):
        """Load the pack, degrading gracefully when a provider cannot start.

        ONNX Runtime advertises ``TensorrtExecutionProvider`` even when the
        ``nvinfer`` runtime is missing; the failure only surfaces when the
        session is created.  Fall back to CUDA, then CPU, instead of
        crashing.  ``auto`` mode is speed-first: TensorRT with FP16 engines,
        then tuned CUDA.
        """
        from insightface.app import FaceAnalysis
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        order = [self.gpu_mode]
        if self.gpu_mode in {"auto", "tensorrt"}:
            order += ["cuda", "cpu"]
        elif self.gpu_mode == "cuda":
            order += ["cpu"]

        attempts: list[str] = []
        seen: set[str] = set()
        last_exc: Exception | None = None
        for mode in order:
            if mode in seen:
                continue
            seen.add(mode)
            try:
                providers = gpu.provider_chain(
                    mode, self.device_id, self.fp16, self.workspace_mb
                )
                app = FaceAnalysis(
                    name=self.model,
                    allowed_modules=["detection", "recognition"],
                    providers=providers,
                )
                on_gpu = any(
                    name in {"TensorrtExecutionProvider", "CUDAExecutionProvider"}
                    for name in gpu.provider_names(providers)
                )
                app.prepare(
                    ctx_id=self.device_id if on_gpu else -1,
                    det_size=det_size,
                )
            except Exception as exc:
                last_exc = exc
                attempts.append(f"{mode}: {exc}")
                continue
            info = gpu.describe(providers, mode, self.fp16)
            info["workspace_mb"] = self.workspace_mb
            info["threads"] = self.threads
            info["attempts"] = attempts
            return app, providers, info
        raise RuntimeError(
            "could not load the face engine: " + "; ".join(attempts)
        ) from last_exc

    def get(self, image_bgr: np.ndarray) -> list:
        if image_bgr is None or image_bgr.size == 0:
            return []
        candidates = self.detect(image_bgr)
        for face in candidates:
            self.recognize(image_bgr, face)
        return candidates

    def detect(
        self,
        image_bgr: np.ndarray,
        crowd_tiles: bool | None = None,
        det_size: tuple[int, int] | None = None,
    ) -> list:
        use_tiles = self.crowd_tiles if crowd_tiles is None else bool(crowd_tiles)
        size = det_size or self.det_size
        candidates = []
        bboxes, kpss = self.app.det_model.detect(image_bgr, input_size=size, max_num=0)
        for i, row in enumerate(bboxes):
            candidates.append(Face(
                bbox=row[:4],
                kps=kpss[i] if kpss is not None else None,
                det_score=float(row[4]),
            ))
        h, w = image_bgr.shape[:2]
        # Overlapping tiles improve recall for small faces in a wide crowd
        # without changing the ArcFace alignment or gallery format.
        if use_tiles and max(h, w) > 960:
            tile_w, tile_h = min(w, 960), min(h, 960)
            xs = sorted(set([0, max(0, w - tile_w), max(0, (w - tile_w) // 2)]))
            ys = sorted(set([0, max(0, h - tile_h), max(0, (h - tile_h) // 2)]))
            for y in ys:
                for x in xs:
                    if x == 0 and y == 0:
                        continue
                    tile = image_bgr[y:y + tile_h, x:x + tile_w]
                    tb, tk = self.app.det_model.detect(tile, input_size=size, max_num=0)
                    for i, row in enumerate(tb):
                        face = Face(
                            bbox=row[:4],
                            kps=tk[i] if tk is not None else None,
                            det_score=float(row[4]),
                        )
                        face.bbox = np.asarray(face.bbox, dtype=np.float32) + np.array([x, y, x, y], np.float32)
                        if getattr(face, "kps", None) is not None:
                            face.kps = np.asarray(face.kps, dtype=np.float32) + np.array([x, y], np.float32)
                        candidates.append(face)
        unique = []
        for face in sorted(candidates, key=lambda f: float(f.det_score), reverse=True):
            b = np.asarray(face.bbox, dtype=np.float32)
            if not any(_iou_float(b, np.asarray(old.bbox, dtype=np.float32)) > 0.45 for old in unique):
                unique.append(face)
        return sorted(unique, key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]), reverse=True)

    def recognize(self, image_bgr: np.ndarray, face) -> np.ndarray:
        self.app.models["recognition"].get(image_bgr, face)
        return self.embedding(face)

    def warmup(self) -> None:
        """Prime both CUDA graphs before the first real frame."""
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        faces = self.detect(dummy, crowd_tiles=False, det_size=(320, 320))
        if not faces:
            faces = [Face(
                bbox=np.array([80, 80, 240, 240], dtype=np.float32),
                kps=np.array([
                    [120, 130], [200, 130], [160, 180], [120, 220], [200, 220],
                ], dtype=np.float32),
                det_score=1.0,
            )]
        self.recognize(dummy, faces[0])

    @staticmethod
    def embedding(face) -> np.ndarray:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = face.embedding
            emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
        return np.asarray(emb, dtype=np.float32).reshape(-1)

    @staticmethod
    def box(face) -> list[int]:
        x1, y1, x2, y2 = [int(round(float(x))) for x in face.bbox]
        return [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]


def face_quality(face, image_bgr: np.ndarray) -> dict:
    """Return a 0-1 quality score plus the measurements behind it.

    The evidence engine only lets good observations vote, so a blurry or
    half-turned frame cannot confirm an identity by itself.
    """
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = StrongFaceEngine.box(face)
    face_ratio = bh / max(1, h)
    crop = image_bgr[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
    sharpness = brightness = 0.0
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())

    yaw = pitch = None
    kps = getattr(face, "kps", None)
    if kps is not None and len(kps) >= 3:
        pts = np.asarray(kps, dtype=np.float32)
        eye_gap = float(np.linalg.norm(pts[0] - pts[1]))
        if eye_gap > 1e-3:
            eye_mid = (pts[0] + pts[1]) * 0.5
            yaw = float((pts[2][0] - eye_mid[0]) / eye_gap)
            pitch = float((pts[2][1] - eye_mid[1]) / eye_gap)

    size_score = min(1.0, max(0.0, (face_ratio - 0.08) / 0.30))
    sharp_score = min(1.0, sharpness / 120.0)
    light_score = max(0.0, 1.0 - abs(brightness - 135.0) / 135.0)
    pose_score = 1.0
    if yaw is not None and pitch is not None:
        yaw_penalty = max(0.0, abs(yaw) - 0.25) / 0.35
        pitch_penalty = max(0.0, abs(pitch - 0.55) - 0.25) / 0.50
        pose_score = max(0.0, 1.0 - yaw_penalty - pitch_penalty)
    det_score = max(0.0, min(1.0, float(getattr(face, "det_score", 0.0))))
    score = (
        0.35 * det_score
        + 0.25 * size_score
        + 0.20 * sharp_score
        + 0.10 * pose_score
        + 0.10 * light_score
    )
    return {
        "score": round(float(score), 3),
        "usable": bool(score >= 0.35 and face_ratio >= 0.08),
        "face_ratio": round(face_ratio, 3),
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
        "yaw": round(yaw, 3) if yaw is not None else None,
        "pitch": round(pitch, 3) if pitch is not None else None,
        "det_score": round(det_score, 3),
    }


def _iou_float(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / union if union else 0.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for normalized or raw ArcFace vectors."""
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


class StrongGallery:
    """FAISS inner-product index for thousands of normalized ArcFace vectors."""

    def __init__(self, dim: int = 512, model: str = "buffalo_l") -> None:
        self.dim = int(dim)
        self.model = str(model or "buffalo_l")
        self.threshold = 0.42
        self.margin_threshold = 0.04
        self.names: list[str] = []
        self.thumbs: list[str] = []
        self.views: list[str] = []
        self.embeddings = np.zeros((0, self.dim), dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.dim)

    def rebuild(self) -> None:
        if len(self.thumbs) < len(self.names):
            self.thumbs += [""] * (len(self.names) - len(self.thumbs))
        if len(self.views) < len(self.names):
            self.views += ["sample"] * (len(self.names) - len(self.views))
        self.index = faiss.IndexFlatIP(self.dim)
        if len(self.embeddings):
            self.index.add(np.ascontiguousarray(self.embeddings.astype(np.float32)))

    def add(
        self,
        name: str,
        embedding: np.ndarray,
        thumbnail: str | None = None,
        view: str | None = None,
    ) -> None:
        emb = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if emb.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim}-D embedding, got {emb.shape[1]}")
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        self.names.append(str(name))
        self.thumbs.append(str(thumbnail or ""))
        self.views.append(str(view or "sample"))
        self.embeddings = np.vstack((self.embeddings, emb))
        self.index.add(emb)

    def add_many(self, name: str, entries: list[dict], replace: bool = False) -> int:
        """Save a labeled multi-angle profile. Returns the new sample count."""
        if replace:
            self.remove(name)
        for entry in entries:
            self.add(
                name,
                entry["embedding"],
                entry.get("thumb"),
                entry.get("view"),
            )
        return self.profile(name)["samples"]

    def remove(self, name: str) -> int:
        keep = [i for i, existing in enumerate(self.names) if existing != name]
        removed = len(self.names) - len(keep)
        if not removed:
            return 0
        self.names = [self.names[i] for i in keep]
        self.thumbs = [self.thumbs[i] for i in keep]
        self.views = [self.views[i] for i in keep]
        self.embeddings = self.embeddings[keep]
        self.rebuild()
        return removed

    def rename(self, old: str, new: str) -> int:
        """Rename every sample of ``old``; merge when ``new`` already exists."""
        new = str(new).strip()
        if not new:
            raise ValueError("new name is required")
        if new in self.names:
            return self.merge(old, new)
        changed = 0
        for index, existing in enumerate(self.names):
            if existing == old:
                self.names[index] = new
                changed += 1
        return changed

    def merge(self, source: str, target: str, dedupe: float = 0.985) -> int:
        """Move samples from ``source`` into ``target`` and drop near-duplicates."""
        source, target = str(source), str(target)
        if source == target:
            return 0
        source_indexes = [i for i, name in enumerate(self.names) if name == source]
        if not source_indexes:
            return 0
        target_indexes = [i for i, name in enumerate(self.names) if name == target]
        moved = 0
        for index in source_indexes:
            embedding = self.embeddings[index]
            if any(cosine(embedding, self.embeddings[j]) >= dedupe for j in target_indexes):
                continue
            self.names.append(target)
            self.thumbs.append(self.thumbs[index])
            self.views.append(self.views[index])
            self.embeddings = np.vstack((self.embeddings, embedding.reshape(1, -1)))
            target_indexes.append(len(self.names) - 1)
            moved += 1
        self.remove(source)
        return moved

    def profile(self, name: str) -> dict:
        indexes = [i for i, existing in enumerate(self.names) if existing == name]
        return {
            "samples": len(indexes),
            "views": [self.views[i] for i in indexes if i < len(self.views)],
            "thumbs": [self.thumbs[i] for i in indexes if i < len(self.thumbs)],
            "embeddings": [self.embeddings[i] for i in indexes],
        }

    def identify(self, embedding: np.ndarray, top_k: int = 5) -> dict:
        if not self.names:
            return {"identity": None, "known": False, "score": 0.0, "margin": 0.0, "top": []}
        q = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        # Search enough neighbours to cover several saved angles per identity.
        k = min(len(self.names), max(16, top_k * 8))
        scores, positions = self.index.search(q, k)
        per_name: dict[str, list[float]] = {}
        best_view: dict[str, str] = {}
        for score, pos in zip(scores[0], positions[0]):
            if pos < 0:
                continue
            name = self.names[int(pos)]
            value = float(score)
            per_name.setdefault(name, []).append(value)
            if name not in best_view or value > max(per_name[name][:-1], default=-1.0):
                best_view[name] = self.views[int(pos)] if int(pos) < len(self.views) else "sample"
        ranking = sorted(
            ((name, max(values)) for name, values in per_name.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        best_name, best_score = ranking[0]
        margin = best_score - ranking[1][1] if len(ranking) > 1 else 1.0
        accepted = best_score >= self.threshold and margin >= self.margin_threshold
        support_cut = max(0.30, best_score - 0.12)
        support = sum(1 for s in per_name[best_name] if s >= support_cut)
        return {
            "identity": best_name if accepted else None,
            "known": accepted,
            "score": round(best_score, 4),
            "margin": round(margin, 4),
            "samples": len(per_name[best_name]),
            "support": support,
            "best_view": best_view.get(best_name, "sample"),
            "top": [
                {
                    "identity": name,
                    "score": round(score, 4),
                    "samples": len(per_name[name]),
                }
                for name, score in ranking[:top_k]
            ],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            names=np.asarray(self.names),
            thumbnails=np.asarray(self.thumbs),
            views=np.asarray(self.views),
            meta=np.asarray(json.dumps({
                "dim": self.dim,
                "model": self.model,
                "threshold": self.threshold,
                "margin_threshold": self.margin_threshold,
            })),
        )

    @classmethod
    def load(cls, path: str | Path) -> "StrongGallery":
        data = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        out = cls(int(meta.get("dim", 512)), str(meta.get("model", "buffalo_l")))
        out.threshold = float(meta.get("threshold", 0.42))
        out.margin_threshold = float(meta.get("margin_threshold", 0.04))
        out.names = [str(x) for x in data["names"]]
        thumbs = [str(x) for x in data["thumbnails"]] if "thumbnails" in data else []
        views = [str(x) for x in data["views"]] if "views" in data else []
        out.thumbs = (thumbs + [""] * len(out.names))[:len(out.names)]
        out.views = (views + ["sample"] * len(out.names))[:len(out.names)]
        out.embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        out.rebuild()
        return out

    def summary(self) -> dict:
        profiles = {}
        for name in dict.fromkeys(self.names):
            profile = self.profile(name)
            profiles[name] = {
                "samples": profile["samples"],
                "views": sorted(set(profile["views"])),
            }
        return {
            "engine": f"{self.model} / SCRFD + ArcFace",
            "model": self.model,
            "identities": len(profiles),
            "samples": len(self.names),
            "multi_angle_identities": sum(
                1 for item in profiles.values() if len(item["views"]) >= 3
            ),
            "profiles": profiles,
            "dimension": self.dim,
            "threshold": self.threshold,
            "margin_threshold": self.margin_threshold,
            "index": "FAISS IndexFlatIP",
        }
