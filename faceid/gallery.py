"""Identity gallery: enroll embeddings, score, decide known vs unknown."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .embed import l2_normalize


@dataclass
class Match:
    identity: str | None
    score: float
    margin: float
    ranking: list[tuple[str, float]] = field(default_factory=list)
    accepted: bool = False

    def top(self, k: int = 5) -> list[tuple[str, float]]:
        return self.ranking[:k]


class FaceGallery:
    """A set of labelled embeddings plus cosine matching.

    Aggregation modes
    -----------------
    max       : identity score = best matching enrolled sample (default)
    centroid  : identity score = cosine to the mean embedding of that identity
    mean      : identity score = mean cosine over that identity's samples
    """

    def __init__(self, dim: int = config.EMBEDDING_DIM) -> None:
        self.dim = int(dim)
        self.threshold: float = config.DEFAULT_THRESHOLD
        self.margin_threshold: float = config.DEFAULT_MARGIN
        self.agg: str = "max"
        self.meta: dict = {}

        self._ids: list[str] = []
        self._embs: list[np.ndarray] = []
        self._index: dict[str, list[int]] = {}
        self._centroids: np.ndarray | None = None
        self._order: list[str] | None = None

    # ------------------------------------------------------------------ build
    def add(self, identity: str, embedding: np.ndarray) -> None:
        emb = l2_normalize(embedding)
        if emb.shape[0] != self.dim:
            raise ValueError(f"expected {self.dim}-D embedding, got {emb.shape[0]}")
        self._ids.append(str(identity))
        self._embs.append(emb)
        self._index.setdefault(str(identity), []).append(len(self._ids) - 1)
        self._centroids = None
        self._order = None

    def add_many(self, identities: list[str], embeddings: np.ndarray) -> None:
        for ident, emb in zip(identities, np.atleast_2d(embeddings)):
            self.add(ident, emb)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def identities(self) -> list[str]:
        return sorted(self._index)

    @property
    def samples_per_identity(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._index.items()}

    def samples(self, identity: str) -> np.ndarray:
        """All enrolled embeddings for one identity, shape (n, dim)."""
        return self._matrix()[self._index[identity]]

    def _matrix(self) -> np.ndarray:
        return np.stack(self._embs) if self._embs else np.zeros((0, self.dim), np.float32)

    def _centroid_matrix(self) -> np.ndarray:
        if self._centroids is None:
            ids = self.identities
            self._order = ids
            self._centroids = np.stack(
                [l2_normalize(self._matrix()[self._index[i]].mean(axis=0)) for i in ids]
            )
        return self._centroids

    # ------------------------------------------------------------------ score
    def score_matrix(self, embeddings: np.ndarray, agg: str | None = None) -> tuple[list[str], np.ndarray]:
        """(identity ids, scores) with shape (n_embeddings, n_identities)."""
        agg = agg or self.agg
        E = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        ids = self.identities

        if agg == "centroid":
            C = self._centroid_matrix()
            return ids, E @ C.T

        S = E @ self._matrix().T  # (M, N_samples)
        out = np.empty((E.shape[0], len(ids)), dtype=np.float32)
        for j, ident in enumerate(ids):
            cols = S[:, self._index[ident]]
            out[:, j] = cols.max(axis=1) if agg == "max" else cols.mean(axis=1)
        return ids, out

    def identify(
        self,
        embedding: np.ndarray,
        threshold: float | None = None,
        margin_threshold: float | None = None,
        agg: str | None = None,
        top_k: int = 5,
    ) -> Match:
        threshold = self.threshold if threshold is None else float(threshold)
        margin_threshold = self.margin_threshold if margin_threshold is None else float(margin_threshold)

        ids, scores = self.score_matrix(np.asarray(embedding, np.float32)[None, :], agg)
        if not ids:
            return Match(None, 0.0, 0.0, [], False)

        row = scores[0]
        order = np.argsort(-row)
        ranking = [(ids[i], float(row[i])) for i in order[: max(top_k, 2)]]
        best_id, best_score = ranking[0]
        margin = best_score - ranking[1][1] if len(ranking) > 1 else 1.0

        accepted = bool(best_score >= threshold and margin >= margin_threshold)
        return Match(
            identity=best_id if accepted else None,
            score=best_score,
            margin=margin,
            ranking=ranking,
            accepted=accepted,
        )

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta)
        meta.update(
            {
                "dim": self.dim,
                "threshold": self.threshold,
                "margin_threshold": self.margin_threshold,
                "agg": self.agg,
                "n_samples": len(self._ids),
                "identities": self.identities,
            }
        )
        np.savez_compressed(
            path,
            embeddings=self._matrix(),
            identities=np.array(self._ids),
            meta=np.array(json.dumps(meta)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FaceGallery":
        data = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        gal = cls(dim=int(meta.get("dim", config.EMBEDDING_DIM)))
        gal.add_many([str(x) for x in data["identities"]], data["embeddings"])
        gal.threshold = float(meta.get("threshold", config.DEFAULT_THRESHOLD))
        gal.margin_threshold = float(meta.get("margin_threshold", config.DEFAULT_MARGIN))
        gal.agg = str(meta.get("agg", "max"))
        gal.meta = {k: v for k, v in meta.items() if k not in {"identities"}}
        return gal

    def summary(self) -> dict:
        counts = self.samples_per_identity
        return {
            "identities": len(counts),
            "samples": len(self._ids),
            "samples_per_identity": {
                "min": min(counts.values()) if counts else 0,
                "max": max(counts.values()) if counts else 0,
                "mean": round(float(np.mean(list(counts.values()))), 2) if counts else 0.0,
            },
            "threshold": round(self.threshold, 4),
            "margin_threshold": round(self.margin_threshold, 4),
            "agg": self.agg,
        }
