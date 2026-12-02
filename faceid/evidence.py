"""Track-level identity evidence instead of one-frame threshold decisions.

A single good frame should not be enough to mark someone present.  This module
accumulates quality-weighted similarity evidence for each tracked person and
only confirms an identity after enough observations over time.  Ambiguous
tracks stay ``uncertain`` and can be sent to the human review queue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class EvidenceDecision:
    status: str
    identity: str | None
    confidence: float
    margin: float
    hits: int
    low_quality: int
    dwell_seconds: float
    evidence: dict[str, float] = field(default_factory=dict)
    unknown_evidence: float = 0.0
    newly_confirmed: bool = False

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "identity": self.identity,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "hits": self.hits,
            "low_quality": self.low_quality,
            "dwell_seconds": round(self.dwell_seconds, 2),
            "evidence": {name: round(value, 3) for name, value in self.evidence.items()},
            "unknown_evidence": round(self.unknown_evidence, 3),
            "newly_confirmed": self.newly_confirmed,
        }


@dataclass
class _TrackState:
    track_id: int
    first_seen: float
    last_seen: float
    hits: int = 0
    low_quality: int = 0
    scores: dict[str, float] = field(default_factory=dict)
    unknown: float = 0.0
    confirmed: str | None = None
    confirmed_at: float | None = None
    conflict_hits: int = 0


class TrackEvidenceEngine:
    """Quality-weighted evidence accumulator for live face tracks."""

    def __init__(
        self,
        threshold: float = 0.42,
        margin_threshold: float = 0.04,
        min_hits: int = 3,
        dwell_seconds: float = 1.0,
        min_quality: float = 0.30,
        min_share: float = 0.55,
        min_margin: float = 0.10,
        max_gap: float = 1.5,
    ) -> None:
        self.threshold = float(threshold)
        self.margin_threshold = float(margin_threshold)
        self.min_hits = max(1, int(min_hits))
        self.dwell_seconds = max(0.0, float(dwell_seconds))
        self.min_quality = max(0.0, min(1.0, float(min_quality)))
        self.min_share = max(0.0, min(1.0, float(min_share)))
        self.min_margin = max(0.0, min(1.0, float(min_margin)))
        self.max_gap = max(0.1, float(max_gap))
        self._states: dict[int, _TrackState] = {}

    def update(
        self,
        track_id: int,
        match: dict,
        quality: float,
        now: float | None = None,
    ) -> EvidenceDecision:
        moment = time.monotonic() if now is None else float(now)
        state = self._states.get(track_id)
        if state is None or moment - state.last_seen > self.max_gap:
            state = _TrackState(track_id=int(track_id), first_seen=moment, last_seen=moment)
            self._states[int(track_id)] = state
        state.last_seen = moment

        top = match.get("top") or []
        weight = max(0.05, min(1.0, float(quality)))
        if not top or weight < self.min_quality:
            state.low_quality += 1
            return self._decide(state, moment)

        best = top[0]
        best_score = float(best.get("score", 0.0))
        floor = max(0.0, self.threshold - 0.12)
        added = False
        for candidate in top[:5]:
            name = str(candidate.get("identity") or "").strip()
            score = float(candidate.get("score", 0.0))
            if not name or score <= floor:
                continue
            state.scores[name] = state.scores.get(name, 0.0) + weight * (score - floor)
            added = True
        if best_score < self.threshold:
            state.unknown += weight * max(0.02, self.threshold - best_score)
        if added:
            state.hits += 1
        return self._decide(state, moment)

    def _decide(self, state: _TrackState, now: float) -> EvidenceDecision:
        total = sum(state.scores.values()) + state.unknown
        ranking = sorted(state.scores.items(), key=lambda item: item[1], reverse=True)
        top_name = ranking[0][0] if ranking else None
        top_score = ranking[0][1] if ranking else 0.0
        second_score = ranking[1][1] if len(ranking) > 1 else 0.0
        share = top_score / total if total > 1e-9 else 0.0
        margin = (top_score - second_score) / total if total > 1e-9 else 0.0
        dwell = max(0.0, now - state.first_seen)
        newly_confirmed = False

        if state.confirmed:
            if top_name == state.confirmed:
                status = "known"
                state.conflict_hits = 0
            else:
                state.conflict_hits += 1
                status = "uncertain"
                if state.conflict_hits >= 3:
                    state.confirmed = None
                    state.confirmed_at = None
                    state.conflict_hits = 0
        elif (
            top_name
            and state.hits >= self.min_hits
            and dwell >= self.dwell_seconds
            and share >= self.min_share
            and margin >= self.min_margin
        ):
            state.confirmed = top_name
            state.confirmed_at = now
            status = "known"
            newly_confirmed = True
        elif top_name and top_score > state.unknown and share >= 0.35:
            status = "uncertain"
        else:
            status = "unknown"

        identity = state.confirmed if status == "known" else (top_name if status == "uncertain" else None)
        return EvidenceDecision(
            status=status,
            identity=identity,
            confidence=share,
            margin=margin,
            hits=state.hits,
            low_quality=state.low_quality,
            dwell_seconds=dwell,
            evidence=dict(state.scores),
            unknown_evidence=state.unknown,
            newly_confirmed=newly_confirmed,
        )

    def forget(self, track_id: int) -> None:
        self._states.pop(int(track_id), None)

    def prune(self, active_track_ids: set[int], now: float | None = None) -> None:
        moment = time.monotonic() if now is None else float(now)
        for track_id, state in list(self._states.items()):
            if track_id not in active_track_ids and moment - state.last_seen > self.max_gap:
                self._states.pop(track_id, None)
