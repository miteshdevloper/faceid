"""Accuracy / latency measurement for an enrolled gallery."""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import imread
from .detect import FaceDetector
from .embed import FaceEmbedder
from .gallery import FaceGallery

FAR_LABELS = {1e-2: "1e-2", 1e-3: "1e-3"}


@dataclass
class AggMetrics:
    agg: str
    top1: float
    top5: float
    top1_macro: float
    eer: float
    tar_at_far: dict[str, float]
    thresholds: dict[str, float]
    genuine_mean: float
    impostor_mean: float


@dataclass
class Report:
    n_identities: int
    n_enroll: int
    n_test: int
    n_missed: int
    per_id_enroll: int
    seed: int
    results: list[AggMetrics] = field(default_factory=list)
    open_set: dict | None = None
    latency: dict | None = None

    @property
    def best(self) -> AggMetrics:
        return max(self.results, key=lambda r: (r.top1_macro, r.top1))

    def table(self) -> str:
        lines = [
            f"identities: {self.n_identities}   enrolled images: {self.n_enroll}   "
            f"test images: {self.n_test}   undetected: {self.n_missed}",
            "",
            f"{'scoring':<10} {'top-1':>7} {'top-5':>7} {'top-1*':>8} {'EER':>7} "
            f"{'TAR@1e-2':>9} {'TAR@1e-3':>9}",
            "-" * 66,
        ]
        for r in self.results:
            lines.append(
                f"{r.agg:<10} {r.top1 * 100:6.2f}% {r.top5 * 100:6.2f}% "
                f"{r.top1_macro * 100:7.2f}% {r.eer * 100:6.2f}% "
                f"{r.tar_at_far.get('1e-2', 0) * 100:8.2f}% "
                f"{r.tar_at_far.get('1e-3', 0) * 100:8.2f}%"
            )
        lines.append("-" * 66)
        lines.append("top-1* = macro average over identities, so one person with hundreds")
        lines.append("         of photos cannot dominate the number.")
        if self.open_set:
            o = self.open_set
            lines.append("")
            lines.append(
                f"open-set: {o['n_unknown_images']} images of {o['n_unknown_identities']} "
                f"never-enrolled people -> {o['rejection_rate'] * 100:.1f}% rejected as "
                f"unknown (threshold {o['threshold']:.3f})"
            )
        if self.latency:
            l = self.latency
            lines.append("")
            lines.append(
                f"latency: detect {l['detect_ms']:.2f} ms + embed {l['embed_ms']:.2f} ms "
                f"= {l['total_ms']:.2f} ms/face ({l['fps']:.0f} faces/s, CPU, "
                f"{l['model_mb']:.1f} MB of models)"
            )
        return "\n".join(lines)


# --------------------------------------------------------------- primitives
def _eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    tpr = np.cumsum(labels) / max(len(genuine), 1)
    fpr = np.cumsum(1.0 - labels) / max(len(impostor), 1)
    gap = np.abs(fpr - (1.0 - tpr))
    i = int(np.argmin(gap))
    return float((fpr[i] + (1.0 - tpr[i])) / 2.0)


def _tar_at_far(genuine: np.ndarray, impostor: np.ndarray, far: float) -> tuple[float, float]:
    thr = float(np.quantile(impostor, 1.0 - far, method="higher"))
    return float(np.mean(genuine >= thr)), thr


def _rng_for(identity: str, seed: int) -> np.random.Generator:
    return np.random.default_rng((seed * 1_000_003 + zlib.crc32(identity.encode("utf-8"))) & 0x7FFFFFFF)


def calibrate_threshold(
    embs_by_id: dict[str, list[np.ndarray]],
    far: float = 1e-3,
    max_rows: int = 2500,
    seed: int = 0,
) -> float:
    """Pick the cosine threshold that yields ~`far` false accepts on this gallery.

    Uses within-identity pairs as genuine scores and cross-identity pairs as
    impostor scores, so it needs no extra data beyond what was enrolled.
    """
    ids = list(embs_by_id)
    if len(ids) < 2:
        return 0.363

    genuine: list[float] = []
    for embs in embs_by_id.values():
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                genuine.append(float(np.dot(embs[i], embs[j])))

    flat = np.stack([e for embs in embs_by_id.values() for e in embs])
    owner = np.concatenate([[k] * len(v) for k, v in enumerate(embs_by_id.values())])

    if len(flat) > max_rows:
        pick = np.random.default_rng(seed).choice(len(flat), max_rows, replace=False)
        flat, owner = flat[pick], owner[pick]

    S = flat @ flat.T
    iu = np.triu_indices(len(flat), 1)
    vals = S[iu]
    cross = owner[iu[0]] != owner[iu[1]]
    impostor = vals[cross]

    if impostor.size == 0:
        return 0.363

    thr = float(np.quantile(impostor, 1.0 - far, method="higher"))
    # never allow a threshold that would reject most genuine pairs
    if genuine:
        floor = float(np.quantile(genuine, 0.01))
        thr = min(thr, floor)
    return round(thr, 4)


# ------------------------------------------------------------------- extract
def extract_records(
    paths_by_id: dict[str, list[Path]],
    detector: FaceDetector,
    embedder: FaceEmbedder,
    max_side: int = 1024,
    verbose: bool = False,
) -> tuple[list[tuple[str, Path, np.ndarray]], list[Path]]:
    """Run detect+embed over a dataset. Returns (identity, path, embedding) rows."""
    rows: list[tuple[str, Path, np.ndarray]] = []
    missed: list[Path] = []
    total = sum(len(v) for v in paths_by_id.values())
    done = 0
    for ident, paths in paths_by_id.items():
        for p in paths:
            img = imread(p)
            emb = None
            if img is not None:
                faces = detector.detect(img, max_side=max_side)
                if faces:
                    emb = embedder.embed(img, faces[0])
            if emb is None:
                missed.append(p)
            else:
                rows.append((ident, p, emb))
            done += 1
            if verbose and done % 250 == 0:
                print(f"  embedded {done}/{total}", flush=True)
    return rows, missed


# -------------------------------------------------------------------- score
def evaluate_records(
    rows: list[tuple[str, Path, np.ndarray]],
    per_id: int = 3,
    test_cap: int | None = 20,
    seed: int = 0,
    aggs: tuple[str, ...] = ("max", "centroid", "mean"),
) -> tuple[list[AggMetrics], dict[str, FaceGallery], int, int]:
    """Split each identity into enroll/test, then score closed-set + verification."""
    by_id: dict[str, list[np.ndarray]] = {}
    for ident, _p, emb in rows:
        by_id.setdefault(ident, []).append(emb)

    enroll_set: dict[str, list[np.ndarray]] = {}
    test_embs: list[np.ndarray] = []
    test_ids: list[str] = []
    for ident, embs in by_id.items():
        if len(embs) < per_id + 1:
            continue
        order = _rng_for(ident, seed).permutation(len(embs))
        ordered = [embs[i] for i in order]
        enroll_set[ident] = ordered[:per_id]
        rest = ordered[per_id:]
        if test_cap:
            rest = rest[:test_cap]
        test_embs.extend(rest)
        test_ids.extend([ident] * len(rest))

    if not enroll_set:
        raise RuntimeError("not enough images per identity for an evaluation split")

    E_test = np.stack(test_embs)
    results: list[AggMetrics] = []
    galleries: dict[str, FaceGallery] = {}

    for agg in aggs:
        gal = FaceGallery(dim=E_test.shape[1])
        gal.agg = agg
        for ident, embs in enroll_set.items():
            for emb in embs:
                gal.add(ident, emb)
        galleries[agg] = gal

        ids, S = gal.score_matrix(E_test, agg)
        pos = {name: i for i, name in enumerate(ids)}
        true_idx = np.array([pos[t] for t in test_ids])
        rows_idx = np.arange(len(test_ids))

        top1_hits = S.argmax(axis=1) == true_idx
        top5_hits = (np.argsort(-S, axis=1)[:, :5] == true_idx[:, None]).any(axis=1)

        genuine = S[rows_idx, true_idx]
        masked = S.copy()
        masked[rows_idx, true_idx] = -np.inf
        impostor = masked.max(axis=1)

        per_id_acc: dict[str, list[bool]] = {}
        for ident, hit in zip(test_ids, top1_hits):
            per_id_acc.setdefault(ident, []).append(bool(hit))

        tar: dict[str, float] = {}
        thr: dict[str, float] = {}
        for far, label in FAR_LABELS.items():
            t, th = _tar_at_far(genuine, impostor, far)
            tar[label] = t
            thr[label] = th

        results.append(
            AggMetrics(
                agg=agg,
                top1=float(top1_hits.mean()),
                top5=float(top5_hits.mean()),
                top1_macro=float(np.mean([np.mean(v) for v in per_id_acc.values()])),
                eer=_eer(genuine, impostor),
                tar_at_far=tar,
                thresholds=thr,
                genuine_mean=float(genuine.mean()),
                impostor_mean=float(impostor.mean()),
            )
        )

    n_enroll = sum(len(v) for v in enroll_set.values())
    return results, galleries, n_enroll, len(test_ids)


def open_set_check(
    gallery: FaceGallery,
    unknown_rows: list[tuple[str, Path, np.ndarray]],
    threshold: float,
    test_cap: int = 5,
    agg: str = "max",
) -> dict | None:
    """Measure how often never-enrolled people are correctly rejected."""
    per_unknown: dict[str, list[np.ndarray]] = {}
    for ident, _p, emb in unknown_rows:
        per_unknown.setdefault(ident, []).append(emb)
    if not per_unknown:
        return None

    sample = [e for embs in per_unknown.values() for e in embs[:test_cap]]
    _, S = gallery.score_matrix(np.stack(sample), agg)
    best = S.max(axis=1)
    return {
        "n_unknown_identities": len(per_unknown),
        "n_unknown_images": len(sample),
        "rejection_rate": float(np.mean(best < threshold)),
        "threshold": float(threshold),
    }


# ---------------------------------------------------------------- benchmark
def benchmark(
    detector: FaceDetector,
    embedder: FaceEmbedder,
    sample_paths: list[Path],
    model_mb: float = 0.0,
) -> dict:
    """Time detect and embed separately on real images."""
    imgs = [im for im in (imread(p) for p in sample_paths) if im is not None]
    if not imgs:
        return {}

    faces_per_img = []
    for img in imgs[:5]:
        f = detector.detect(img)
        if f:
            faces_per_img.append(f[0])
    if not faces_per_img:
        return {}

    # warm up
    for _ in range(3):
        detector.detect(imgs[0])

    t0 = time.perf_counter()
    n_det = 0
    for img in imgs:
        n_det += len(detector.detect(img))
    detect_ms = (time.perf_counter() - t0) * 1000.0 / len(imgs)

    face = faces_per_img[0]
    aligned = embedder.align(imgs[0], face)
    for _ in range(3):
        embedder.embed_aligned(aligned)

    t0 = time.perf_counter()
    for _ in range(max(20, len(imgs))):
        embedder.embed_aligned(aligned)
    embed_ms = (time.perf_counter() - t0) * 1000.0 / max(20, len(imgs))

    total_ms = detect_ms + embed_ms
    return {
        "detect_ms": detect_ms,
        "embed_ms": embed_ms,
        "total_ms": total_ms,
        "fps": 1000.0 / total_ms if total_ms > 0 else 0.0,
        "model_mb": float(model_mb),
        "faces_per_image": float(np.mean([len(detector.detect(i)) for i in imgs[:10]])),
    }


# -------------------------------------------------------------- orchestrate
def run_evaluation(
    known_paths: dict[str, list[Path]],
    unknown_paths: dict[str, list[Path]] | None,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    per_id: int = 3,
    test_cap: int = 20,
    seed: int = 0,
    max_side: int = 1024,
    model_mb: float = 0.0,
    verbose: bool = True,
) -> tuple[Report, FaceGallery]:
    rows, missed = extract_records(known_paths, detector, embedder, max_side, verbose)
    results, galleries, n_enroll, n_test = evaluate_records(rows, per_id, test_cap, seed)

    best = max(results, key=lambda r: (r.top1_macro, r.top1))
    gallery = galleries[best.agg]
    gallery.threshold = best.thresholds.get("1e-3", gallery.threshold)
    gallery.margin_threshold = 0.0
    gallery.meta["calibrated_far"] = 1e-3

    report = Report(
        n_identities=len(galleries[best.agg].identities),
        n_enroll=n_enroll,
        n_test=n_test,
        n_missed=len(missed),
        per_id_enroll=per_id,
        seed=seed,
        results=results,
    )

    if unknown_paths:
        urows, _ = extract_records(unknown_paths, detector, embedder, max_side, False)
        report.open_set = open_set_check(gallery, urows, gallery.threshold, agg=best.agg)

    flat = [p for paths in known_paths.values() for p in paths]
    step = max(1, len(flat) // 120)
    report.latency = benchmark(detector, embedder, flat[::step][:120], model_mb)

    return report, gallery
