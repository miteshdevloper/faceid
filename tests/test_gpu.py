import numpy as np
import pytest

from faceid import gpu
from faceid.strong import StrongGallery


def test_cpu_mode_is_cpu_only():
    assert gpu.provider_chain("cpu") == ["CPUExecutionProvider"]


@pytest.mark.parametrize("mode", ["auto", "tensorrt", "cuda"])
def test_chain_always_falls_back_to_cpu(mode):
    names = gpu.provider_names(gpu.provider_chain(mode))
    assert names[-1] == "CPUExecutionProvider"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        gpu.provider_chain("tpu")


def test_describe_marks_active_provider():
    cuda = gpu.describe(
        [("CUDAExecutionProvider", {}), "CPUExecutionProvider"], "cuda", True
    )
    assert cuda["active"] == "cuda"
    # FP16 is only meaningful for TensorRT engines here.
    assert cuda["fp16"] is False

    trt = gpu.describe(
        [("TensorrtExecutionProvider", {}), "CPUExecutionProvider"], "auto", True
    )
    assert trt["active"] == "tensorrt"
    assert trt["fp16"] is True


def test_gallery_remembers_which_model_built_it(tmp_path):
    gallery = StrongGallery(4, "antelopev2")
    gallery.add("alice", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    path = tmp_path / "gallery.npz"
    gallery.save(path)

    loaded = StrongGallery.load(path)
    assert loaded.model == "antelopev2"
    assert loaded.summary()["model"] == "antelopev2"


def test_gallery_without_model_metadata_defaults_to_buffalo_l(tmp_path):
    gallery = StrongGallery(4)
    gallery.add("bob", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    path = tmp_path / "legacy.npz"
    gallery.save(path)

    assert StrongGallery.load(path).model == "buffalo_l"
