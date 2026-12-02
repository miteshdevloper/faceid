"""Hardware detection and memory-safe tuning profiles.

The deployment target is a small edge box: a 4 GB dedicated GPU, 8 GB of
system RAM and an i5.  Three ONNX graphs share that VRAM (SCRFD detection,
ArcFace recognition, YOLOv5n body detection), and system RAM must stay
well below 8 GB so the OS and a browser still have room.

``recommend()`` turns the detected hardware into a single profile that the
server applies: detection canvas, tiling, person guidance, FP16, TensorRT
workspace and worker-thread count.  Explicit CLI flags always win over the
profile.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from functools import lru_cache

PROFILES = ("auto", "edge", "balanced", "quality", "max", "cpu")

# Leave this much system RAM to the OS, the browser and Python itself.
RAM_RESERVE_MB = 2600


def _run(cmd: list[str], timeout: float = 4.0) -> str | None:
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


@lru_cache(maxsize=1)
def gpu_memory_mb() -> int | None:
    """Total dedicated VRAM in MiB, or ``None`` when there is no NVIDIA GPU.

    Uses ``nvidia-smi`` rather than a CUDA query so this stays importable
    on machines without the driver.
    """
    text = _run([
        "nvidia-smi",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    ])
    if not text:
        return None
    try:
        return max(int(float(line)) for line in text.splitlines() if line.strip())
    except ValueError:
        return None


_LAST_GPU_USE = 0.0
_GPU_USE_CACHE: dict | None = None


def gpu_usage_mb(refresh: float = 5.0) -> dict | None:
    """Free/used VRAM, cached so /health polling stays cheap."""
    global _LAST_GPU_USE, _GPU_USE_CACHE
    now = time.monotonic()
    if _GPU_USE_CACHE is not None and now - _LAST_GPU_USE < refresh:
        return _GPU_USE_CACHE
    text = _run([
        "nvidia-smi",
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if not text:
        _GPU_USE_CACHE = None
        _LAST_GPU_USE = now
        return None
    try:
        used, total = (int(float(x)) for x in text.splitlines()[0].split(","))
    except (ValueError, IndexError):
        return None
    _GPU_USE_CACHE = {"used_mb": used, "total_mb": total}
    _LAST_GPU_USE = now
    return _GPU_USE_CACHE


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@lru_cache(maxsize=1)
def system_memory_mb() -> int | None:
    """Total physical RAM in MiB across Windows, Linux and macOS."""
    if sys.platform == "win32":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys // (1024 * 1024))
        except Exception:
            return None
        return None
    try:
        if sys.platform == "darwin":
            text = _run(["sysctl", "-n", "hw.memsize"])
            return int(text) // (1024 * 1024) if text else None
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        return None
    return None


def cpu_threads() -> int:
    """Worker threads that leave headroom on a small i5."""
    cores = os.cpu_count() or 4
    return max(1, min(6, cores - 1))


def recommend(
    profile: str = "auto",
    vram_mb: int | None = None,
    ram_mb: int | None = None,
    cores: int | None = None,
) -> dict:
    """Return a tuning profile for the detected (or supplied) hardware.

    The important trade-off on 4 GB of VRAM is *not* the detection canvas:
    it is keeping body detection (YOLOv5n) on the GPU and skipping the 9x
    cost of full-frame tiling.  Person-guided head crops then recover small
    faces more cheaply than tiles ever could.
    """
    profile = (profile or "auto").strip().lower()
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")

    vram = gpu_memory_mb() if vram_mb is None else vram_mb
    ram = system_memory_mb() if ram_mb is None else ram_mb
    threads = cpu_threads() if cores is None else max(1, int(cores) - 1)

    if profile == "cpu" or not vram:
        chosen = "cpu"
        settings = dict(
            det_size=640,
            tiles=False,
            guided=True,
            fp16=False,
            trt_workspace_mb=0,
            cctv_fps=6.0,
            fast_det_size=320,
        )
    else:
        if profile == "auto":
            # 4 GB cards report 4096 MiB (occasionally 6144), so the edge
            # class covers everything up to ~4.5 GB.
            if vram <= 4608:
                chosen = "edge"
            elif vram <= 6500:
                chosen = "balanced"
            elif vram <= 12000:
                chosen = "quality"
            else:
                chosen = "max"
        else:
            chosen = profile

        if chosen == "edge":
            # 4 GB: fast 640 canvas, guidance instead of tiling.
            settings = dict(
                det_size=640, tiles=False, guided=True, fp16=True,
                trt_workspace_mb=384, cctv_fps=8.0, fast_det_size=320,
            )
        elif chosen == "balanced":
            settings = dict(
                det_size=640, tiles=False, guided=True, fp16=True,
                trt_workspace_mb=768, cctv_fps=10.0, fast_det_size=320,
            )
        elif chosen == "quality":
            settings = dict(
                det_size=960, tiles=True, guided=True, fp16=True,
                trt_workspace_mb=1536, cctv_fps=10.0, fast_det_size=416,
            )
        else:  # max
            settings = dict(
                det_size=1280, tiles=True, guided=True, fp16=True,
                trt_workspace_mb=2048, cctv_fps=15.0, fast_det_size=480,
            )

    ram_budget = None
    if ram:
        ram_budget = max(512, ram - RAM_RESERVE_MB)

    return {
        "profile": chosen,
        "vram_mb": vram,
        "ram_mb": ram,
        "ram_budget_mb": ram_budget,
        "threads": threads,
        # RAM guards: the unknown-face queue and cached thumbnails are the
        # only unbounded structures in the live server.
        "unknown_queue_max": 80 if not ram or ram < 10000 else 200,
        "track_max": 120 if not ram or ram < 10000 else 400,
        **settings,
    }
