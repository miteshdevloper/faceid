from faceid.evidence import TrackEvidenceEngine


def _match(identity="A", score=0.82):
    return {
        "known": True,
        "identity": identity,
        "score": score,
        "margin": 0.4,
        "top": [
            {"identity": identity, "score": score, "samples": 5},
            {"identity": "B", "score": 0.10, "samples": 1},
        ],
    }


def test_identity_needs_hits_and_dwell_time():
    engine = TrackEvidenceEngine(min_hits=3, dwell_seconds=1.0, min_quality=0.3)
    first = engine.update(1, _match(), 0.9, now=100.0)
    second = engine.update(1, _match(), 0.9, now=100.4)
    third = engine.update(1, _match(), 0.9, now=101.1)

    assert first.status != "known"
    assert second.status != "known"
    assert third.status == "known"
    assert third.identity == "A"
    assert third.newly_confirmed is True
    assert third.hits == 3


def test_low_quality_frame_cannot_confirm():
    engine = TrackEvidenceEngine(min_hits=1, dwell_seconds=0.0, min_quality=0.3)
    decision = engine.update(2, _match(), 0.05, now=200.0)
    assert decision.status != "known"
    assert decision.low_quality == 1


def test_unknown_face_stays_unknown():
    engine = TrackEvidenceEngine(min_hits=1, dwell_seconds=0.0, min_quality=0.3)
    weak = {
        "known": False,
        "identity": None,
        "score": 0.12,
        "margin": 0.02,
        "top": [{"identity": "A", "score": 0.12, "samples": 5}],
    }
    decision = engine.update(3, weak, 0.9, now=300.0)
    assert decision.status == "unknown"
    assert decision.identity is None


def test_confirmed_track_survives_a_short_gap():
    engine = TrackEvidenceEngine(min_hits=1, dwell_seconds=0.0, max_gap=1.5)
    assert engine.update(4, _match(), 0.9, now=400.0).status == "known"
    assert engine.update(4, _match(), 0.9, now=400.9).status == "known"
