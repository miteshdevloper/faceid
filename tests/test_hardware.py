from pathlib import Path

import pytest

from faceid import gpu, hardware


def test_edge_profile_fits_four_gb():
    tune = hardware.recommend("auto", vram_mb=4096, ram_mb=8192, cores=4)
    assert tune["profile"] == "edge"
    assert tune["det_size"] == 640
    assert tune["tiles"] is False        # tiling is 9x; use guidance instead
    assert tune["guided"] is True        # YOLO moves to the GPU
    assert tune["fp16"] is True
    assert tune["trt_workspace_mb"] == 384
    assert tune["threads"] == 3


def test_ram_budget_leaves_headroom_on_eight_gb():
    tune = hardware.recommend("auto", vram_mb=4096, ram_mb=8192)
    assert tune["ram_budget_mb"] == 8192 - hardware.RAM_RESERVE_MB
    assert tune["ram_budget_mb"] < 8192
    assert tune["unknown_queue_max"] <= 80


@pytest.mark.parametrize(
    "vram,expected",
    [(2048, "edge"), (4096, "edge"), (8000, "quality"), (16000, "max")],
)
def test_auto_scales_with_vram(vram, expected):
    assert hardware.recommend("auto", vram_mb=vram, ram_mb=16384)["profile"] == expected


def test_explicit_profile_overrides_detection():
    tune = hardware.recommend("quality", vram_mb=4096, ram_mb=8192)
    assert tune["profile"] == "quality"
    assert tune["det_size"] == 960


def test_no_gpu_falls_back_to_cpu_profile():
    tune = hardware.recommend("auto", vram_mb=0, ram_mb=8192)
    assert tune["profile"] == "cpu"
    cpu = hardware.recommend("cpu", vram_mb=4096, ram_mb=8192)
    assert cpu["profile"] == "cpu"
    assert cpu["fp16"] is False
    assert cpu["trt_workspace_mb"] == 0


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError):
        hardware.recommend("nonsense", vram_mb=4096)


def test_tensorrt_workspace_is_scaled_from_mb(tmp_path):
    options = gpu._tensorrt_options(0, True, Path(tmp_path), 384)
    assert options["trt_max_workspace_size"] == 384 * 1024 * 1024
    assert options["trt_fp16_enable"] is True
    assert options["trt_engine_cache_enable"] is True


def test_workspace_has_a_safe_floor(tmp_path):
    assert gpu._tensorrt_options(0, True, Path(tmp_path), 0)["trt_max_workspace_size"] >= 128 * 1024 * 1024


def test_session_options_cap_threads():
    options = gpu.session_options(2)
    assert options.intra_op_num_threads == 2
    assert options.inter_op_num_threads == 1
