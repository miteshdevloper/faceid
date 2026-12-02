"""GPU execution-provider selection for ONNX Runtime.

The strong recognizer runs two ONNX graphs (SCRFD detection + ArcFace
recognition).  Both are small enough that the provider choice, not the
model, decides throughput on a laptop GPU.  This module picks the best
provider available on the machine and configures it for single-stream,
low-latency use:

* ``tensorrt`` - FP16 TensorRT engines, built once and cached on disk.
  Fastest by a wide margin, but requires the NVIDIA TensorRT runtime
  (``nvinfer``).  ONNX Runtime *advertises* this provider even when the
  DLL is missing, so the engine treats a failed load as a fallback, not
  a crash.
* ``cuda``     - cuDNN autotuning with the maximum conv workspace and a
  fixed memory arena.  Always available with ``onnxruntime-gpu``.
* ``cpu``      - last resort.

Keep this module import-light: callers may use it from tests without a
GPU or without onnxruntime installed.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

TRUTHY = {"1", "true", "yes", "on"}


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in TRUTHY


def _nvinfer_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("nvinfer_10.dll", "nvinfer.dll")
    if sys.platform == "darwin":
        return ("libnvinfer.10.dylib", "libnvinfer.dylib")
    return ("libnvinfer.so.10", "libnvinfer.so")


def tensorrt_available() -> bool:
    """True when the TensorRT runtime can actually be loaded.

    A Python ``tensorrt`` package is not enough: ONNX Runtime loads the
    native ``nvinfer`` library itself, so we probe the shared library the
    same way the provider does.
    """
    if _env_flag("FACEID_DISABLE_TENSORRT"):
        return False
    if os.environ.get("FACEID_FORCE_TENSORRT", "").strip().lower() in TRUTHY:
        return True

    # Prefer a direct native probe so a broken pip package cannot lie to us.
    loader = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
    for name in _nvinfer_names():
        try:
            loader(name)
            return True
        except OSError:
            continue
    try:
        import tensorrt  # noqa: F401  (only trust it if the native lib loaded)
    except Exception:
        return False
    return True


def installed_providers() -> list[str]:
    try:
        import onnxruntime as ort
    except Exception:
        return ["CPUExecutionProvider"]
    return list(ort.get_available_providers())


def engine_cache_dir() -> Path:
    configured = os.environ.get("FACEID_TRT_CACHE")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".faceid" / "tensorrt"


def _cuda_options(device_id: int) -> dict:
    return {
        "device_id": int(device_id),
        # Exhaustive search costs a second at warm-up and then picks the
        # fastest cuDNN kernel for the fixed 640/320 input shapes.
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "cudnn_conv_use_max_workspace": "1",
        # Keep the arena fixed instead of growing it frame by frame.
        "arena_extend_strategy": "kSameAsRequested",
        "do_copy_in_default_stream": "1",
    }


def _tensorrt_options(device_id: int, fp16: bool, cache: Path, workspace_mb: int = 768) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    # Workspace is per session and three graphs share the card, so keep it
    # small on a 4 GB GPU and let the profile raise it when VRAM allows.
    workspace = max(128, int(workspace_mb)) * 1024 * 1024
    return {
        "device_id": int(device_id),
        "trt_fp16_enable": bool(fp16),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache),
        "trt_timing_cache_enable": True,
        "trt_builder_optimization_level": 3,
        "trt_max_workspace_size": workspace,
        "trt_min_subgraph_size": 3,
    }


def provider_chain(
    mode: str = "auto",
    device_id: int = 0,
    fp16: bool = True,
    workspace_mb: int = 768,
) -> list:
    """Return an ONNX Runtime ``providers`` list for the requested mode.

    ``mode`` may be ``auto``, ``tensorrt``, ``cuda`` or ``cpu``.  ``auto``
    prefers TensorRT, then CUDA, then CPU.  Explicit modes still fall back
    in the usual order so a bad flag never makes the server unusable.
    """
    mode = (mode or "auto").strip().lower()
    if mode not in {"auto", "tensorrt", "cuda", "cpu"}:
        raise ValueError(f"unknown gpu mode: {mode}")

    available = installed_providers()
    has_cuda = "CUDAExecutionProvider" in available
    has_trt = "TensorrtExecutionProvider" in available

    if mode == "cpu":
        return ["CPUExecutionProvider"]

    chain: list = []
    if mode in {"auto", "tensorrt"} and has_trt and (mode == "tensorrt" or tensorrt_available()):
        chain.append((
            "TensorrtExecutionProvider",
            _tensorrt_options(device_id, fp16, engine_cache_dir(), workspace_mb),
        ))
    if mode in {"auto", "tensorrt", "cuda"} and has_cuda:
        chain.append(("CUDAExecutionProvider", _cuda_options(device_id)))
    chain.append("CPUExecutionProvider")
    return chain


def provider_names(providers: list) -> list[str]:
    return [p[0] if isinstance(p, (tuple, list)) else str(p) for p in providers]


def session_options(threads: int = 4):
    """Conservative ONNX Runtime options for a small CPU next to a GPU.

    GPU sessions leave the CPU almost idle, so limiting intra-op threads
    keeps an i5 responsive (and stops ORT from spawning a thread per core).
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads))
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_mem_pattern = True
    options.log_severity_level = 3
    return options


def limit_cpu_threads(threads: int) -> None:
    """Cap OpenMP/BLAS pools before any model is created."""
    value = str(max(1, int(threads)))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, value)


def describe(providers: list, mode: str, fp16: bool) -> dict:
    """Small dict for ``/health`` and startup logs."""
    names = provider_names(providers)
    active = "tensorrt" if "TensorrtExecutionProvider" in names else (
        "cuda" if "CUDAExecutionProvider" in names else "cpu"
    )
    return {
        "mode": (mode or "auto").lower(),
        "active": active,
        "providers": names,
        "fp16": bool(fp16 and active == "tensorrt"),
        "tensorrt_library": tensorrt_available(),
    }
