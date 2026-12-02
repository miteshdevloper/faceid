import cv2
import numpy as np

from faceid.detbench import format_table, list_images, run_detbench
from faceid.person import Person


class _Face:
    def __init__(self, bbox, score=0.9):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = float(score)
        self.kps = None


class _Engine:
    def detect(self, image, crowd_tiles=True, det_size=None):
        if image.shape[:2] == (480, 640):
            return [_Face([100, 50, 180, 150], 0.8)]
        return [_Face([10, 10, 50, 60], 0.91)]


class _People:
    def detect(self, image):
        return [Person(400, 200, 100, 200, 0.9)]


def _write(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((480, 640, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_list_images_uses_subfolder_as_identity(tmp_path):
    _write(tmp_path / "alice" / "a.jpg", 40)
    _write(tmp_path / "bob" / "b.png", 80)
    _write(tmp_path / "flat.jpg", 120)

    items = list_images(tmp_path)

    labels = {path.name: label for path, label in items}
    assert labels["a.jpg"] == "alice"
    assert labels["b.png"] == "bob"
    assert labels["flat.jpg"] is None


def test_list_images_honours_limit(tmp_path):
    for index in range(5):
        _write(tmp_path / f"{index}.jpg", index * 20)
    assert len(list_images(tmp_path, limit=3)) == 3


def test_guided_mode_finds_an_extra_face(tmp_path):
    _write(tmp_path / "one.jpg", 60)
    images = list_images(tmp_path)

    results = run_detbench(
        _Engine(),
        None,
        images,
        ["full", "guided"],
        person_detector=_People(),
        repeats=1,
    )

    by_mode = {item.mode: item for item in results}
    assert by_mode["full"].faces == 1
    assert by_mode["guided"].faces == 2
    assert by_mode["guided"].guided_faces == 1
    assert by_mode["guided"].new_vs_full == 1
    assert by_mode["guided"].missed_vs_full == 0
    assert by_mode["full"].new_vs_full == 0


def test_table_reports_every_mode(tmp_path):
    _write(tmp_path / "one.jpg", 60)
    results = run_detbench(
        _Engine(),
        None,
        list_images(tmp_path),
        ["full", "tiles"],
        repeats=1,
    )

    table = format_table(results)
    assert "full" in table
    assert "tiles" in table
    assert "mean ms" in table
