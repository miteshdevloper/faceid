import numpy as np
import pytest

from faceid.fusion import DualGallery, FusedMatch, TemporalVoter
from faceid.gallery import FaceGallery
from faceid.embed import l2_normalize


def _unit(rng, dim=128):
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _gallery(rng, n_ids=5, per_id=3):
    gal = FaceGallery()
    truth = {}
    for i in range(n_ids):
        base = _unit(rng)
        truth[f"id{i}"] = base
        for _ in range(per_id):
            gal.add(f"id{i}", l2_normalize(base + 0.35 * _unit(rng)))
    return gal, truth


def test_l2_normalize_is_unit_length():
    v = np.array([3.0, 4.0], dtype=np.float32)
    assert np.isclose(np.linalg.norm(l2_normalize(v)), 1.0)


def test_identify_returns_correct_identity():
    rng = np.random.default_rng(0)
    gal, truth = _gallery(rng)
    probe = l2_normalize(truth["id2"] + 0.2 * _unit(rng))
    match = gal.identify(probe, threshold=-1.0, margin_threshold=0.0)
    assert match.accepted
    assert match.identity == "id2"
    assert 0.0 < match.score <= 1.0001


def test_threshold_rejects_unknown_face():
    rng = np.random.default_rng(1)
    gal, _ = _gallery(rng)
    stranger = _unit(rng)
    match = gal.identify(stranger, threshold=0.9, margin_threshold=0.0)
    assert match.identity is None
    assert not match.accepted
    # ranking still explains why it was rejected
    assert len(match.ranking) >= 2


def test_aggregators_agree_on_easy_probe():
    rng = np.random.default_rng(2)
    gal, truth = _gallery(rng)
    probe = l2_normalize(truth["id0"] + 0.1 * _unit(rng))
    for agg in ("max", "centroid", "mean"):
        m = gal.identify(probe, threshold=-1.0, margin_threshold=0.0, agg=agg)
        assert m.identity == "id0", agg


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    gal, _ = _gallery(rng)
    gal.threshold = 0.42
    gal.agg = "centroid"
    path = gal.save(tmp_path / "g.npz")

    back = FaceGallery.load(path)
    assert back.identities == gal.identities
    assert len(back) == len(gal)
    assert back.threshold == pytest.approx(0.42)
    assert back.agg == "centroid"
    np.testing.assert_allclose(back.samples("id1"), gal.samples("id1"), rtol=1e-6)


def test_score_matrix_shape():
    rng = np.random.default_rng(4)
    gal, _ = _gallery(rng, n_ids=7, per_id=2)
    ids, S = gal.score_matrix(np.stack([_unit(rng) for _ in range(4)]))
    assert S.shape == (4, 7)
    assert ids == gal.identities


def test_empty_gallery_is_safe():
    gal = FaceGallery()
    m = gal.identify(_unit(np.random.default_rng(5)))
    assert m.identity is None and not m.accepted


def test_fusion_blends_face_and_body_scores():
    rng = np.random.default_rng(6)
    face_gal, truth = _gallery(rng, n_ids=3, per_id=2)
    body_gal = FaceGallery()
    for name, base in truth.items():
        for _ in range(2):
            body_gal.add(name, l2_normalize(base + 0.3 * _unit(rng)))
    face_gal.threshold = body_gal.threshold = -1.0
    body_gal.margin_threshold = 0.0

    dual = DualGallery(face_gal, body_gal, face_weight=0.6, body_weight=0.4)
    probe_face = l2_normalize(truth["id1"] + 0.1 * _unit(rng))
    probe_body = l2_normalize(truth["id1"] + 0.1 * _unit(rng))
    m = dual.identify(probe_face, probe_body)

    assert m.identity == "id1" and m.known
    assert m.face is not None and m.body is not None
    assert m.score == pytest.approx(0.6 * m.face.score + 0.4 * m.body.score, abs=1e-6)


def test_fusion_allows_face_only_match():
    rng = np.random.default_rng(7)
    face_gal, truth = _gallery(rng, n_ids=3, per_id=2)
    body_gal = FaceGallery()
    face_gal.threshold = -1.0
    dual = DualGallery(face_gal, body_gal, face_weight=0.6, body_weight=0.4)

    m = dual.identify(l2_normalize(truth["id2"] + 0.1 * _unit(rng)), None)
    assert m.identity == "id2" and m.known
    assert m.face is not None and m.body is None


def test_low_quality_face_is_downweighted():
    rng = np.random.default_rng(8)
    face_gal, truth = _gallery(rng, n_ids=3, per_id=2)
    body_gal = FaceGallery()
    for name, base in truth.items():
        for _ in range(2):
            body_gal.add(name, l2_normalize(base + 0.25 * _unit(rng)))
    face_gal.threshold = body_gal.threshold = -1.0
    dual = DualGallery(face_gal, body_gal, face_weight=0.7, body_weight=0.3,
                       margin_threshold=0.0)

    wrong_face = l2_normalize(truth["id0"] + 0.01 * _unit(rng))
    right_body = l2_normalize(truth["id1"] + 0.01 * _unit(rng))
    sharp = dual.identify(wrong_face, right_body, face_quality=1.0, body_quality=1.0)
    blurry = dual.identify(wrong_face, right_body, face_quality=0.05, body_quality=1.0)

    assert sharp.identity == "id0"
    assert blurry.identity == "id1"


def test_temporal_voter_ignores_one_stray_frame():
    def m(name, score):
        other = "id2" if name == "id1" else "id1"
        return FusedMatch(
            identity=name, known=True, score=score, margin=0.2,
            ranking=[(name, score), (other, score - 0.2)],
            threshold=0.5,
        )

    voter = TemporalVoter(window=4, min_votes=2, decay=0.7)
    out = None
    for name in ("id1", "id1", "id2", "id1"):
        out = voter.update(m(name, 0.82 if name == "id1" else 0.88))
    assert out.identity == "id1"
    assert out.evidence >= 2
