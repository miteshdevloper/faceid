"""Dataset helpers: LFW (sample data) and plain `identity/image.jpg` folders."""

from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np

from . import config


def imread(path: str | Path) -> np.ndarray | None:
    """Read an image from a path that may contain non-ASCII characters."""
    try:
        buf = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


# --------------------------------------------------------------------- LFW
def lfw_candidates() -> list[Path]:
    cands = [
        Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled",
        config.DATA_DIR / "lfw" / "lfw_funneled",
        config.DATA_DIR / "lfw",
    ]
    return cands


def find_lfw_root() -> Path | None:
    for c in lfw_candidates():
        if c.is_dir() and any(p.is_dir() for p in c.iterdir()):
            return c
    return None


def ensure_lfw(min_faces_per_person: int = 10) -> Path:
    """Download/extract LFW through scikit-learn, then return the raw image root."""
    root = find_lfw_root()
    if root is not None:
        return root

    try:
        from sklearn.datasets import fetch_lfw_people
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "scikit-learn is required to fetch the LFW sample dataset "
            "(pip install scikit-learn), or pass --data <folder>."
        ) from exc

    print("Fetching LFW (first run downloads ~230 MB)...", flush=True)
    fetch_lfw_people(min_faces_per_person=min_faces_per_person, color=True, resize=1.0)
    root = find_lfw_root()
    if root is None:
        raise RuntimeError("LFW download finished but the image folder was not found")
    return root


def _images_in(dirpath: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in dirpath.iterdir() if p.is_file() and p.suffix.lower() in exts)


def index_folder(root: str | Path) -> dict[str, list[Path]]:
    """`root/<identity>/*.jpg` -> {identity: [paths]}, ignoring empty identities."""
    root = Path(root)
    out: dict[str, list[Path]] = {}
    for child in sorted(root.iterdir()):
        if child.is_dir():
            imgs = _images_in(child)
            if imgs:
                out[child.name] = imgs
    if not out:
        raise RuntimeError(f"no `identity/image.jpg` folders found under {root}")
    return out


def pick_identities(
    paths_by_id: dict[str, list[Path]],
    n_identities: int | None = 100,
    min_images: int = 2,
) -> dict[str, list[Path]]:
    """Keep identities with enough images, richest first, then cap the count."""
    kept = {k: v for k, v in paths_by_id.items() if len(v) >= min_images}
    if not kept:
        raise RuntimeError(f"no identity has >= {min_images} images")
    ordered = sorted(kept.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if n_identities:
        ordered = ordered[:n_identities]
    return dict(ordered)


def cap_per_identity(
    paths_by_id: dict[str, list[Path]], cap: int, seed: int = 0
) -> dict[str, list[Path]]:
    """Randomly keep at most `cap` images per identity (deterministic per name)."""
    if cap <= 0:
        return paths_by_id
    out: dict[str, list[Path]] = {}
    for ident, paths in paths_by_id.items():
        if len(paths) <= cap:
            out[ident] = paths
            continue
        rng = np.random.default_rng(
            (seed * 1_000_003 + zlib.crc32(ident.encode("utf-8"))) & 0x7FFFFFFF
        )
        keep = np.sort(rng.choice(len(paths), cap, replace=False))
        out[ident] = [paths[i] for i in keep]
    return out
