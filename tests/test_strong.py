import numpy as np

from faceid.strong import StrongGallery, cosine, face_quality
from faceid.strong_server import no_face_guidance, pose_guidance


def _unit(rng, dim=8):
    value = rng.normal(size=dim).astype(np.float32)
    return value / np.linalg.norm(value)


def test_multi_angle_profile_is_reported_and_matched():
    rng = np.random.default_rng(10)
    gallery = StrongGallery(dim=8)
    gallery.threshold = -1.0
    gallery.margin_threshold = 0.0
    base = _unit(rng)
    views = [base + 0.12 * _unit(rng) for _ in range(4)]
    gallery.add_many("A", [
        {"embedding": view, "view": name, "thumb": f"thumb-{name}"}
        for view, name in zip(views, ["front", "slight-left", "left-profile", "right-profile"])
    ])

    match = gallery.identify(views[2] + 0.03 * _unit(rng))
    assert match["identity"] == "A"
    assert match["samples"] == 4
    assert match["support"] >= 2
    assert match["best_view"] == "left-profile"
    assert match["top"][0]["samples"] == 4


def test_re_enroll_replaces_old_single_reference():
    rng = np.random.default_rng(11)
    gallery = StrongGallery(dim=8)
    gallery.add("A", _unit(rng), "old", "old-photo")
    assert gallery.summary()["samples"] == 1

    count = gallery.add_many("A", [
        {"embedding": _unit(rng), "view": "front"},
        {"embedding": _unit(rng), "view": "slight-left"},
        {"embedding": _unit(rng), "view": "left-profile"},
    ], replace=True)

    assert count == 3
    assert gallery.summary()["samples"] == 3
    assert gallery.summary()["multi_angle_identities"] == 1
    assert "old-photo" not in gallery.profile("A")["views"]


def test_save_load_preserves_labels_and_thumbnails(tmp_path):
    rng = np.random.default_rng(12)
    gallery = StrongGallery(dim=8)
    gallery.add("A", _unit(rng), "one", "front")
    gallery.add("A", _unit(rng), "two", "left-profile")
    path = tmp_path / "profile.npz"
    gallery.save(path)

    loaded = StrongGallery.load(path)
    profile = loaded.profile("A")
    assert profile["views"] == ["front", "left-profile"]
    assert profile["thumbs"] == ["one", "two"]
    assert profile["samples"] == 2


def test_cosine_separates_repeated_angle_from_new_angle():
    rng = np.random.default_rng(13)
    face = _unit(rng)
    same = face + 0.001 * _unit(rng)
    other = _unit(rng)
    other = other - cosine(face, other) * face
    assert cosine(face, same) > 0.985
    assert abs(cosine(face, other)) < 0.05


class _FakeFace:
    def __init__(self, bbox, kps):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.kps = np.asarray(kps, dtype=np.float32)


def _clear_face(nose_x=320.0):
    # Eye midpoint is (320, 180), eye distance is 100 px, nose y gives pitch 0.55.
    return _FakeFace(
        [230, 100, 410, 340],
        [[270, 180], [370, 180], [nose_x, 235], [285, 290], [355, 290]],
    )


def test_pose_guidance_accepts_front_face():
    image = np.full((480, 640, 3), 140, dtype=np.uint8)
    guide = pose_guidance(_clear_face(), image, "front")
    assert guide["ready"] is True
    assert guide["message"] == "Good — hold still"
    assert guide["yaw"] == 0.0


def test_pose_guidance_points_the_right_way_for_yaw():
    image = np.full((480, 640, 3), 140, dtype=np.uint8)
    # Nose shifted to image right = subject turned LEFT.
    front = pose_guidance(_clear_face(nose_x=335), image, "front")
    assert front["ready"] is False
    assert "RIGHT" in front["message"]
    # The same pose is not yet a LEFT profile, so it asks for more LEFT.
    profile = pose_guidance(_clear_face(nose_x=335), image, "left-profile")
    assert "LEFT" in profile["message"]


def test_no_face_guidance_is_not_ready():
    guide = no_face_guidance()
    assert guide["ready"] is False
    assert "no face" in guide["message"].lower()


def test_merge_moves_unique_samples_and_drops_duplicates():
    rng = np.random.default_rng(13)
    gallery = StrongGallery(dim=8)
    shared = _unit(rng)
    gallery.add("old", shared, "a", "front")
    gallery.add("old", _unit(rng), "b", "left-profile")
    gallery.add("new", shared.copy(), "c", "front")

    moved = gallery.merge("old", "new")

    assert moved == 1
    assert gallery.profile("old")["samples"] == 0
    assert gallery.profile("new")["samples"] == 2


def test_rename_moves_samples_and_merges_when_target_exists():
    rng = np.random.default_rng(14)
    gallery = StrongGallery(dim=8)
    gallery.add("old", _unit(rng), "a", "front")
    gallery.add("old", _unit(rng), "b", "left-profile")

    assert gallery.rename("old", "renamed") == 2
    assert gallery.profile("renamed")["samples"] == 2
    assert gallery.profile("old")["samples"] == 0

    gallery.add("other", _unit(rng), "c", "front")
    assert gallery.rename("other", "renamed") == 1
    assert gallery.profile("renamed")["samples"] == 3


def test_face_quality_rejects_tiny_face():
    image = np.full((480, 640, 3), 140, dtype=np.uint8)
    tiny = _FakeFace(
        [10, 10, 30, 30],
        [[15, 18], [25, 18], [20, 23], [16, 28], [24, 28]],
    )
    quality = face_quality(tiny, image)
    assert quality["usable"] is False
    assert quality["score"] < 0.35
