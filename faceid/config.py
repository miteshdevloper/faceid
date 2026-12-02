"""Paths and default settings."""

from __future__ import annotations

import os
from pathlib import Path

# .../faceid/faceid/config.py -> .../faceid
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
GALLERY_DIR = PROJECT_ROOT / "galleries"
DATA_DIR = PROJECT_ROOT / "data"

ATTENDANCE_ON_TIME = os.getenv("FACEID_ON_TIME", "09:00").strip() or "09:00"

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
EMBEDDER_FILE = "face_recognition_sface_2021dec.onnx"
PERSON_DETECTOR_FILE = "yolov5n.onnx"
PERSON_REID_STATIC_FILE = "osnet_x0_25_msmt17.onnx"
PERSON_REID_FILE = "osnet_x0_25_dynamic.onnx"

DETECTOR_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
EMBEDDER_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
PERSON_DETECTOR_URL = (
    "https://raw.githubusercontent.com/doleron/yolov5-opencv-cpp-python/main/"
    "config_files/yolov5n.onnx"
)
PERSON_REID_STATIC_URL = (
    "https://huggingface.co/kornia/osnet/resolve/main/osnet_x0_25_msmt17.onnx"
)

# Matching defaults. 0.363 is the cosine threshold published with SFace for
# LFW-style verification at a low false-accept rate; we recalibrate on the
# enrolled gallery at runtime when possible.
DEFAULT_THRESHOLD = 0.363
DEFAULT_MARGIN = 0.10

EMBEDDING_DIM = 128

def attendance_db_path() -> Path:
    return Path(os.environ.get("FACEID_ATTENDANCE_DB", PROJECT_ROOT / "attendance.db"))


def default_rtsp_url() -> str | None:
    """RTSP URL from env or the ATL KA CHASMMA converter's saved camera file."""
    env = os.environ.get("FACEID_RTSP_URL")
    if env:
        return env
    path = Path(os.environ.get("FACEID_RTSP_URL_FILE", r"D:\converter\camera_url.txt"))
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line.lower().startswith("rtsp://"):
            return line
    return None


def detector_path() -> Path:
    return Path(os.environ.get("FACEID_DETECTOR", MODEL_DIR / DETECTOR_FILE))


def embedder_path() -> Path:
    return Path(os.environ.get("FACEID_EMBEDDER", MODEL_DIR / EMBEDDER_FILE))


def default_gallery_path() -> Path:
    return Path(os.environ.get("FACEID_GALLERY", GALLERY_DIR / "default.npz"))


def live_gallery_path() -> Path:
    """Gallery used by the live pages: prefer the prepared 100-person LFW set."""
    env = os.environ.get("FACEID_GALLERY")
    if env:
        return Path(env)
    prepared = GALLERY_DIR / "lfw100.npz"
    return prepared if prepared.exists() else default_gallery_path()
