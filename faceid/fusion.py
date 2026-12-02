"""Face + body score fusion for CCTV-style recognition.

Two upgrades over plain score blending:

* quality weighting — a blurry face or a cut-off body contributes less;
* temporal voting — several frames of evidence must agree before a name is
  shown, which removes the single-frame flicker common with CCTV.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gallery import FaceGallery, Match


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


@dataclass
class FusedMatch:
    identity: str | None
    known: bool
    score: float
    margin: float
    ranking: list[tuple[str, float]]
    threshold: float = 0.0
    face: Match | None = None
    body: Match | None = None
    face_quality: float = 0.0
    body_quality: float = 0.0
    evidence: int = 0


class DualGallery:
    """Two independent cosine galleries whose scores are blended at match time.

    Keeping them separate means a person can be enrolled with face only, body
    only, or both. Missing modalities simply do not contribute to the score.
    """

    def __init__(
        self,
        face: FaceGallery,
        body: FaceGallery | None = None,
        face_weight: float = 0.65,
        body_weight: float = 0.35,
        margin_threshold: float = 0.02,
    ) -> None:
        self.face = face
        self.body = body
        self.face_weight = max(0.0, float(face_weight))
        self.body_weight = max(0.0, float(body_weight))
        self.margin_threshold = max(0.0, float(margin_threshold))

    @classmethod
    def load(
        cls,
        face_path: str | Path,
        body_path: str | Path | None = None,
        face_weight: float = 0.65,
        body_weight: float = 0.35,
        margin_threshold: float = 0.02,
    ) -> "DualGallery":
        face = FaceGallery.load(face_path)
        body = None
        if body_path and Path(body_path).exists():
            body = FaceGallery.load(body_path)
            body.dim = 512
        return cls(face, body, face_weight, body_weight, margin_threshold)

    @property
    def identities(self) -> list[str]:
        ids = set(self.face.identities)
        if self.body is not None:
            ids.update(self.body.identities)
        return sorted(ids)

    def add(
        self,
        identity: str,
        face_embedding: np.ndarray | None = None,
        body_embedding: np.ndarray | None = None,
    ) -> None:
        if face_embedding is not None and face_embedding.shape[0] != self.face.dim:
            raise ValueError(f"face embedding must be {self.face.dim}-D")
        if face_embedding is not None:
            self.face.add(identity, face_embedding)
        if body_embedding is not None and self.body is not None:
            if body_embedding.shape[0] != 512:
                raise ValueError("body embedding must be 512-D")
            self.body.add(identity, body_embedding)

    def save(self, face_path: str | Path, body_path: str | Path | None = None) -> None:
        self.face.save(face_path)
        if self.body is not None and body_path is not None:
            self.body.save(body_path)

    def identify(
        self,
        face_embedding: np.ndarray | None = None,
        body_embedding: np.ndarray | None = None,
        top_k: int = 5,
        face_quality: float = 1.0,
        body_quality: float = 1.0,
    ) -> FusedMatch:
        ids = self.identities
        if not ids:
            return FusedMatch(None, False, 0.0, 0.0, [])

        fmatch = None
        bmatch = None
        if face_embedding is not None and len(self.face):
            fmatch = self.face.identify(face_embedding, top_k=len(ids))
        if body_embedding is not None and self.body is not None and len(self.body):
            bmatch = self.body.identify(body_embedding, top_k=len(ids))

        fq = _clamp01(face_quality) if fmatch else 0.0
        bq = _clamp01(body_quality) if bmatch else 0.0

        # Low-quality evidence is down-weighted, not discarded: a slightly
        # blurry face still carries identity, but a sharp body can outvote it.
        fw = self.face_weight * (0.25 + 0.75 * fq) if fmatch else 0.0
        bw = self.body_weight * (0.25 + 0.75 * bq) if bmatch else 0.0
        if fw + bw <= 0.0:
            fw, bw = (1.0, 0.0) if fmatch else (0.0, 1.0)
        total = fw + bw
        fw, bw = fw / total, bw / total

        fscores = dict(fmatch.ranking) if fmatch else {}
        bscores = dict(bmatch.ranking) if bmatch else {}
        threshold = fw * self.face.threshold if fmatch else 0.0
        threshold += bw * self.body.threshold if bmatch else 0.0

        fused: dict[str, float] = {}
        for ident in ids:
            fs, bs = fscores.get(ident), bscores.get(ident)
            if fs is not None and bs is not None:
                score = fw * fs + bw * bs
            elif fs is not None:
                score = fs
            elif bs is not None:
                score = bs
            else:
                continue
            fused[ident] = float(score)

        ranking = sorted(fused.items(), key=lambda kv: -kv[1])
        if not ranking:
            return FusedMatch(None, False, 0.0, 0.0, [], threshold, fmatch, bmatch, fq, bq)

        top = ranking[: max(top_k, 2)]
        best_id, best = top[0]
        second = top[1][1] if len(top) > 1 else 0.0
        margin = best - second
        accepted = bool(best >= threshold and margin >= self.margin_threshold)
        return FusedMatch(
            identity=best_id if accepted else None,
            known=accepted,
            score=best,
            margin=margin,
            ranking=top,
            threshold=threshold,
            face=fmatch,
            body=bmatch,
            face_quality=fq,
            body_quality=bq,
        )

    def summary(self) -> dict:
        out = {
            "identities": len(self.identities),
            "face": self.face.summary(),
        }
        out["body"] = self.body.summary() if self.body is not None else None
        out["weights"] = {"face": self.face_weight, "body": self.body_weight}
        out["fusion_margin"] = round(self.margin_threshold, 4)
        return out


class TemporalVoter:
    """Smooth a short history of fused matches into one stable decision.

    A name is only emitted when recent frames agree and the weighted mean
    clears the calibrated threshold. This trades a few hundred milliseconds
    for a large drop in false flips on real camera footage.
    """

    def __init__(self, window: int = 6, min_votes: int = 2, decay: float = 0.72) -> None:
        self.window = max(1, int(window))
        self.min_votes = max(1, int(min_votes))
        self.decay = float(max(0.1, min(1.0, decay)))
        self._history: deque[FusedMatch] = deque(maxlen=self.window)

    def reset(self) -> None:
        self._history.clear()

    def update(self, match: FusedMatch) -> FusedMatch:
        if match is None or not match.ranking:
            self.reset()
            return match

        self._history.append(match)
        scores: dict[str, float] = {}
        threshold = 0.0
        weight_sum = 0.0
        for i, old in enumerate(self._history):
            w = self.decay ** (len(self._history) - 1 - i)
            for name, score in old.ranking:
                scores[name] = scores.get(name, 0.0) + w * score
            threshold += w * old.threshold
            weight_sum += w
        scores = {name: value / weight_sum for name, value in scores.items()}
        threshold /= weight_sum
        ranking = sorted(scores.items(), key=lambda kv: -kv[1])
        best_id, best = ranking[0]
        second = ranking[1][1] if len(ranking) > 1 else 0.0
        margin = best - second

        votes = sum(1 for old in self._history if old.identity == best_id)
        enough = votes >= min(self.min_votes, len(self._history))
        accepted = bool(enough and best >= threshold and margin >= 0.0)

        return FusedMatch(
            identity=best_id if accepted else None,
            known=accepted,
            score=best,
            margin=margin,
            ranking=ranking[: max(5, 0)],
            threshold=threshold,
            face=match.face,
            body=match.body,
            face_quality=match.face_quality,
            body_quality=match.body_quality,
            evidence=votes,
        )
