"""Detection-mode benchmark: full frame vs. tiles vs. person-guided crops.

The harness answers two questions with measurements instead of guesses:

* how much latency does each mode add on this machine;
* how many extra faces does person guidance find that the full pass missed.

If the image folder is laid out as ``root/<identity>/*.jpg`` the harness also
reports top-1 recognition for each mode using the supplied gallery.  A flat
folder is still useful: it reports face counts and latency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from .guided import GuidedFaceDetector
from .strong import StrongFaceEngine, StrongGallery

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ModeResult:
    mode: str
    images: int
    faces: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    guided_faces: int = 0
    new_vs_full: int = 0
    missed_vs_full: int = 0
    top1: float | None = None
    labeled: int = 0
    empty: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def list_images(root: str | Path, limit: int | None = None) -> list[tuple[Path, str | None]]:
    """Return ``(path, label)`` pairs.

    A file directly inside ``root`` has no label.  A file inside a subfolder
    uses that subfolder name as its identity, matching the enrollment layout.
    """
    root = Path(root)
    if root.is_file():
        return [(root, None)]
    items: list[tuple[Path, str | None]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = path.parent.name if path.parent != root else None
        items.append((path, label))
        if limit and len(items) >= limit:
            break
    return items


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / union if union else 0.0


def _unmatched(faces: list, baseline: list, cutoff: float = 0.40) -> int:
    count = 0
    for face in faces:
        box = np.asarray(face.bbox, dtype=np.float32)
        if not any(_iou(box, np.asarray(old.bbox, dtype=np.float32)) >= cutoff for old in baseline):
            count += 1
    return count


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return float(ordered[index])


def _make_detector(
    engine: StrongFaceEngine,
    person_detector,
    mode: str,
) -> GuidedFaceDetector:
    guided = mode.startswith("guided")
    return GuidedFaceDetector(
        engine,
        person_detector if guided else None,
        enabled=guided,
        interval=0.0,
    )


def _detect(detector: GuidedFaceDetector, image: np.ndarray, mode: str) -> list:
    tiled = mode.endswith("+tiles") or mode == "tiles"
    return detector.detect(image, crowd_tiles=tiled, det_size=(640, 640))


def run_detbench(
    engine: StrongFaceEngine,
    gallery: StrongGallery | None,
    images: list[tuple[Path, str | None]],
    modes: list[str],
    person_detector=None,
    repeats: int = 3,
) -> list[ModeResult]:
    if not images:
        return []
    repeats = max(1, int(repeats))
    detectors = {mode: _make_detector(engine, person_detector, mode) for mode in modes}
    results: list[ModeResult] = []
    full_boxes: dict[str, list] = {}

    # Warm every mode once so CUDA graph capture is not charged to image one.
    warm = cv2.imread(str(images[0][0]), cv2.IMREAD_COLOR)
    if warm is not None:
        for mode in modes:
            _detect(detectors[mode], warm, mode)

    for mode in modes:
        latencies: list[float] = []
        total_faces = 0
        guided_faces = 0
        empty = 0
        labeled = 0
        correct = 0
        new_vs_full = 0
        missed_vs_full = 0
        mode_boxes: dict[str, list] = {}

        for path, label in images:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            runs = []
            faces = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                faces = _detect(detectors[mode], image, mode)
                runs.append((time.perf_counter() - t0) * 1000.0)
            latencies.extend(runs)
            total_faces += len(faces)
            if not faces:
                empty += 1
            if mode.startswith("guided"):
                guided_faces += int(detectors[mode].stats().get("guided_faces", 0))
            key = str(path)
            mode_boxes[key] = faces
            if mode == "full":
                full_boxes[key] = faces
            else:
                baseline = full_boxes.get(key)
                if baseline is not None:
                    new_vs_full += _unmatched(faces, baseline)
                    missed_vs_full += _unmatched(baseline, faces)

            if gallery is not None and label:
                labeled += 1
                if not faces:
                    continue
                largest = max(
                    faces,
                    key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
                )
                embedding = engine.recognize(image, largest)
                match = gallery.identify(embedding)
                if match.get("identity") == label:
                    correct += 1

        results.append(ModeResult(
            mode=mode,
            images=len(images),
            faces=total_faces,
            mean_ms=round(float(statistics.fmean(latencies)), 1) if latencies else 0.0,
            p50_ms=round(statistics.median(latencies), 1) if latencies else 0.0,
            p95_ms=round(_percentile(latencies, 0.95), 1),
            guided_faces=guided_faces,
            new_vs_full=new_vs_full,
            missed_vs_full=missed_vs_full,
            top1=round(correct / labeled, 3) if labeled else None,
            labeled=labeled,
            empty=empty,
        ))
    return results


def format_table(results: list[ModeResult]) -> str:
    if not results:
        return "no images found"
    header = f"{'mode':<14}{'faces':>7}{'mean ms':>9}{'p50 ms':>8}{'p95 ms':>8}{'+vs full':>10}{'-vs full':>10}{'top-1':>8}"
    lines = [header, "-" * len(header)]
    for item in results:
        top1 = "-" if item.top1 is None else f"{item.top1:.2%}"
        lines.append(
            f"{item.mode:<14}{item.faces:>7}{item.mean_ms:>9.1f}{item.p50_ms:>8.1f}"
            f"{item.p95_ms:>8.1f}{item.new_vs_full:>10}{item.missed_vs_full:>10}{top1:>8}"
        )
    return "\n".join(lines)
