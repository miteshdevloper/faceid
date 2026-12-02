import numpy as np

from faceid.guided import GuidedFaceDetector, head_region
from faceid.person import Person


class _Face:
    def __init__(self, bbox, score=0.9, kps=None):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = float(score)
        self.kps = None if kps is None else np.asarray(kps, dtype=np.float32)


class _Engine:
    def __init__(self):
        self.calls = []

    def detect(self, image, crowd_tiles=True, det_size=None):
        self.calls.append((image.shape[:2], crowd_tiles, det_size))
        if image.shape[:2] == (480, 640):
            return [_Face([100, 50, 180, 150], 0.80)]
        return [_Face([10, 10, 50, 60], 0.91)]


class _People:
    def __init__(self, people=None):
        self.people = people or []
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return self.people


def _crowd():
    return np.full((480, 640, 3), 120, dtype=np.uint8)


def test_guided_head_crop_is_mapped_back_to_full_frame():
    engine = _Engine()
    people = _People([Person(400, 200, 100, 200, 0.9)])
    detector = GuidedFaceDetector(engine, people, interval=0.0)

    faces = detector.detect(_crowd(), crowd_tiles=True)

    boxes = sorted([tuple(int(v) for v in face.bbox) for face in faces])
    assert (100, 50, 180, 150) in boxes
    assert (400, 198, 440, 248) in boxes
    assert detector.stats()["persons"] == 1
    assert detector.stats()["guided_faces"] == 1


def test_fast_path_skips_yolo_when_a_face_is_already_found():
    engine = _Engine()
    people = _People([Person(400, 200, 100, 200, 0.9)])
    detector = GuidedFaceDetector(engine, people, interval=0.0)

    faces = detector.detect(_crowd(), crowd_tiles=False, det_size=(320, 320))

    assert len(faces) == 1
    assert people.calls == 0
    assert detector.stats()["guided_faces"] == 0


def test_fast_path_falls_back_to_yolo_when_nothing_is_found():
    class EmptyEngine(_Engine):
        def detect(self, image, crowd_tiles=True, det_size=None):
            self.calls.append((image.shape[:2], crowd_tiles, det_size))
            if image.shape[:2] == (480, 640):
                return []
            return [_Face([10, 10, 50, 60], 0.91)]

    engine = EmptyEngine()
    people = _People([Person(400, 200, 100, 200, 0.9)])
    detector = GuidedFaceDetector(engine, people, interval=0.0)

    faces = detector.detect(_crowd(), crowd_tiles=False, det_size=(320, 320))

    assert len(faces) == 1
    assert people.calls == 1


def test_guided_face_overlapping_a_full_face_is_not_duplicated():
    class SameFaceEngine(_Engine):
        def detect(self, image, crowd_tiles=True, det_size=None):
            if image.shape[:2] == (480, 640):
                return [_Face([380, 180, 460, 280], 0.80)]
            return [_Face([0, 0, 80, 100], 0.99)]

    people = _People([Person(400, 200, 100, 200, 0.9)])
    detector = GuidedFaceDetector(SameFaceEngine(), people, interval=0.0)

    faces = detector.detect(_crowd(), crowd_tiles=True)

    assert len(faces) == 1


def test_person_boxes_are_cached_between_frames():
    engine = _Engine()
    people = _People([Person(400, 200, 100, 200, 0.9)])
    detector = GuidedFaceDetector(engine, people, interval=60.0)

    detector.detect(_crowd(), crowd_tiles=True)
    detector.detect(_crowd(), crowd_tiles=True)

    assert people.calls == 1


def test_top_clipped_person_gets_a_taller_head_region():
    clipped = head_region(Person(100, 0, 120, 300, 0.9), 640, 480)
    normal = head_region(Person(100, 80, 120, 300, 0.9), 640, 480)
    assert clipped[3] > normal[3]


def test_disabled_detector_is_a_plain_full_frame_pass():
    engine = _Engine()
    people = _People([Person(400, 200, 100, 200, 0.9)])
    detector = GuidedFaceDetector(engine, people, enabled=False, interval=0.0)

    faces = detector.detect(_crowd(), crowd_tiles=True)

    assert len(faces) == 1
    assert people.calls == 0
