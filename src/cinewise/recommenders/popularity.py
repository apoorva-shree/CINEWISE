"""Popularity-based baseline recommenders (Bayesian Weighted Rating & Most Popular)."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


class PopularityRecommender:
    """Computes Bayesian weighted rating and interaction-count popularity baselines.

    Uses the IMDb-style weighted rating formula:
        WR(i) = (v_i / (v_i + m)) * R_i + (m / (v_i + m)) * C
    where v_i is the movie's train rating count, R_i is its mean train rating,
    C is the global train mean rating, and m is the prior vote-count smoothing term.
    """

    def __init__(self, m: float = 1000.0, strategy: str = "weighted_rating") -> None:
        if strategy not in {"weighted_rating", "count"}:
            raise ValueError(f"Unsupported strategy: {strategy}")
        self.m = float(m)
        self.strategy = strategy
        self.global_mean_: float = 0.0
        self.item_counts_: np.ndarray | None = None
        self.item_means_: np.ndarray | None = None
        self.scores_: np.ndarray | None = None
        self.ranked_indices_: np.ndarray | None = None

    def fit(self, train_csr: sparse.csr_matrix) -> "PopularityRecommender":
        n_movies = train_csr.shape[1]
        csc = train_csr.tocsc()
        counts = np.diff(csc.indptr).astype(np.float64)
        sums = np.asarray(csc.sum(axis=0)).ravel().astype(np.float64)

        total_count = counts.sum()
        self.global_mean_ = float(sums.sum() / total_count) if total_count > 0 else 0.0

        means = np.zeros(n_movies, dtype=np.float64)
        nonzero = counts > 0
        means[nonzero] = sums[nonzero] / counts[nonzero]

        self.item_counts_ = counts.astype(np.int32)
        self.item_means_ = means.astype(np.float32)
        self._compute_scores()

        logger.info(
            "Fitted PopularityRecommender(strategy=%s, m=%.0f): global_mean=%.4f, active_items=%d/%d",
            self.strategy,
            self.m,
            self.global_mean_,
            int(nonzero.sum()),
            n_movies,
        )
        return self

    def _compute_scores(self) -> None:
        assert self.item_counts_ is not None and self.item_means_ is not None
        if self.strategy == "count":
            scores = np.log1p(self.item_counts_.astype(np.float32))
        else:
            v = self.item_counts_.astype(np.float64)
            r = self.item_means_.astype(np.float64)
            wr = (v / (v + self.m)) * r + (self.m / (v + self.m)) * self.global_mean_
            # Unrated movies stay below any reasonably rated item
            wr[v == 0] = self.global_mean_ * 0.5
            scores = wr.astype(np.float32)

        self.scores_ = scores
        self.ranked_indices_ = np.argsort(-scores, kind="mergesort").astype(np.int32)

    def get_scores(self) -> np.ndarray:
        """Return raw popularity scores aligned to canonical m_idx."""
        if self.scores_ is None:
            raise RuntimeError("PopularityRecommender must be fitted before scoring.")
        return self.scores_

    def get_normalized_scores(self) -> np.ndarray:
        """Return [0, 1] min-max normalized popularity scores for hybrid blending."""
        s = self.get_scores()
        lo, hi = float(s.min()), float(s.max())
        if hi <= lo:
            return np.zeros_like(s, dtype=np.float32)
        return ((s - lo) / (hi - lo)).astype(np.float32)

    def recommend_top_k(
        self,
        k: int = 10,
        exclude_indices: np.ndarray | set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-K (m_idx, score) globally, optionally excluding seen indices."""
        if self.ranked_indices_ is None or self.scores_ is None:
            raise RuntimeError("PopularityRecommender must be fitted before recommending.")

        if not exclude_indices:
            top_idx = self.ranked_indices_[:k]
            return top_idx, self.scores_[top_idx]

        excluded = set(int(x) for x in exclude_indices)
        picks: list[int] = []
        for idx in self.ranked_indices_:
            ii = int(idx)
            if ii not in excluded:
                picks.append(ii)
                if len(picks) >= k:
                    break
        arr = np.array(picks, dtype=np.int32)
        return arr, self.scores_[arr]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "m": self.m,
                "strategy": self.strategy,
                "global_mean": self.global_mean_,
                "item_counts": self.item_counts_,
                "item_means": self.item_means_,
                "scores": self.scores_,
                "ranked_indices": self.ranked_indices_,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "PopularityRecommender":
        state = joblib.load(path)
        obj = cls(m=state["m"], strategy=state["strategy"])
        obj.global_mean_ = state["global_mean"]
        obj.item_counts_ = state["item_counts"]
        obj.item_means_ = state["item_means"]
        obj.scores_ = state["scores"]
        obj.ranked_indices_ = state["ranked_indices"]
        return obj
