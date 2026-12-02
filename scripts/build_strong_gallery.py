"""Build a high-accuracy buffalo_l gallery from an image folder.

Example:
  python scripts/build_strong_gallery.py --identities 1000 --per-id 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from faceid.data import find_lfw_root, imread, index_folder, pick_identities  # noqa: E402
from faceid.strong import StrongFaceEngine, StrongGallery  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=find_lfw_root())
    ap.add_argument("--identities", type=int, default=1000)
    ap.add_argument("--per-id", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "galleries" / "buffalo_l_lfw1000.npz")
    args = ap.parse_args()
    if args.data is None:
        raise SystemExit("LFW data is not available")

    selected = pick_identities(index_folder(args.data), args.identities, args.per_id)
    engine = StrongFaceEngine(det_size=(640, 640))
    gallery = StrongGallery(512)
    total = len(selected) * args.per_id
    done = 0

    for identity, paths in selected.items():
        accepted = 0
        for path in paths[: args.per_id]:
            image = imread(path)
            faces = engine.get(image)
            if not faces:
                continue
            # LFW files are one-person images; take the largest/highest-quality face.
            face = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
            gallery.add(identity, engine.embedding(face))
            accepted += 1
            done += 1
            print(f"\rprocessed {done}/{total} images; identities {len(set(gallery.names))}", end="", flush=True)
        if accepted == 0:
            print(f"\nwarning: no usable face for {identity}", file=sys.stderr)

    print()
    gallery.save(args.out)
    print(gallery.summary())
    print(f"saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
