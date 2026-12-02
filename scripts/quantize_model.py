"""Export a ~10 MB INT8 copy of the SFace model.

This is optional and *not* used by the default pipeline. Dynamic INT8
quantization shrinks the file 4x (38.7 MB -> 9.9 MB) and keeps embeddings
almost identical (cosine 0.997 vs fp32 on LFW faces), but on CPU it is
**slower**, because conv weights get dequantized at run time. It is useful
when flash storage or download size matters more than latency, e.g. an
embedded device that runs the ONNX through onnxruntime.

    pip install onnx onnxruntime
    python scripts/quantize_model.py
    # -> models/sface_int8.onnx  (9.9 MB)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import onnx  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

import faceid.config as config  # noqa: E402


def clean(src: Path, dst: Path) -> Path:
    """Drop weights that are also declared as graph inputs.

    The upstream export lists every conv weight in `graph.input`, which blocks
    onnxruntime constant folding and spams warnings. Removing them is a pure
    optimization: outputs are bit-identical.
    """
    model = onnx.load(str(src))
    initializers = {i.name for i in model.graph.initializer}
    kept = [i for i in model.graph.input if i.name not in initializers]
    del model.graph.input[:]
    model.graph.input.extend(kept)
    onnx.save(model, str(dst))
    return dst


def main() -> int:
    src = config.embedder_path()
    if not src.exists():
        print(f"missing {src}; run `python -m faceid models` first", file=sys.stderr)
        return 1

    clean_path = config.MODEL_DIR / "sface_clean.onnx"
    int8_path = config.MODEL_DIR / "sface_int8.onnx"
    clean(src, clean_path)
    quantize_dynamic(str(clean_path), str(int8_path), weight_type=QuantType.QInt8)

    for p in (src, clean_path, int8_path):
        print(f"{p.name:<42} {p.stat().st_size / 1e6:6.2f} MB")
    print(f"\nwrote {int8_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
