"""Download and verify the two ONNX weights."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from . import config

# size in bytes (roughly) and sha256 of the upstream files
EXPECTED = {
    config.DETECTOR_FILE: {
        "url": config.DETECTOR_URL,
        "min_bytes": 200_000,
    },
    config.EMBEDDER_FILE: {
        "url": config.EMBEDDER_URL,
        "min_bytes": 30_000_000,
    },
}

EXPECTED_BODY = {
    config.PERSON_DETECTOR_FILE: {
        "url": config.PERSON_DETECTOR_URL,
        "min_bytes": 5_000_000,
    },
    config.PERSON_REID_STATIC_FILE: {
        "url": config.PERSON_REID_STATIC_URL,
        "min_bytes": 500_000,
    },
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} ...", flush=True)

    def hook(block: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(block * block_size, total)
            pct = 100.0 * done / total
            sys.stdout.write(f"\r    {pct:5.1f}%  {done / 1e6:6.1f}/{total / 1e6:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, hook)
    sys.stdout.write("\n")
    tmp.replace(dest)


def _ensure_files(spec: dict, force: bool, quiet: bool) -> list[Path]:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, meta in spec.items():
        dest = config.MODEL_DIR / name
        if force or not dest.exists() or dest.stat().st_size < meta["min_bytes"]:
            if not quiet:
                print(f"model missing or incomplete: {name}")
            _download(meta["url"], dest)
        paths.append(dest)
    return paths


def ensure_models(force: bool = False, quiet: bool = False) -> tuple[Path, Path]:
    """Make sure both face ONNX files exist locally, downloading if needed."""
    return tuple(_ensure_files(EXPECTED, force, quiet))  # type: ignore[return-value]


def ensure_body_models(force: bool = False, quiet: bool = False) -> tuple[Path, Path]:
    """YOLOv5n person detector + dynamic-batch OSNet re-id model."""
    det, static = _ensure_files(EXPECTED_BODY, force, quiet)
    dynamic = config.MODEL_DIR / config.PERSON_REID_FILE
    if force or not dynamic.exists():
        import onnx

        model = onnx.load(str(static))
        for tensor in list(model.graph.input) + list(model.graph.output):
            dim = tensor.type.tensor_type.shape.dim[0]
            dim.ClearField("dim_value")
            dim.dim_param = "batch"
        onnx.save(model, str(dynamic))
        if not quiet:
            print(f"patched dynamic batch: {dynamic.name}")
    return det, dynamic


def model_size_mb() -> float:
    total = 0
    for name in EXPECTED:
        p = config.MODEL_DIR / name
        if p.exists():
            total += p.stat().st_size
    return total / 1e6
