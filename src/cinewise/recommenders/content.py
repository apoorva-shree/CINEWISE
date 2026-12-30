"""Content-based recommender using L2-normalized TF-IDF & cosine similarity."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


class ContentBasedRecommender:
    """Recommends similar movies and personalized items from TF-IDF metadata features.

    Supports two memory-safe modes:
    1. Similar movies: uses precomputed top-K cosine neighbors (stored as compact
       int32/float32 arrays, ~35 MB for 87.5K movies) or on-the-fly single-row dot product.
    2. Personalized ranking: constructs a user's TF-IDF profile vector as a weighted
       average of positively rated movie vectors, then scores the full catalog in <1 ms.
    """

    def __init__(
        self,
        top_k_neighbors: int = 50,
        min_positive_rating: float = 3.5,
        batch_size: int = 512,
    ) -> None:
        self.top_k_neighbors = int(top_k_neighbors)
        self.min_positive_rating = float(min_positive_rating)
        self.batch_size = int(batch_size)
        self.X_content_: sparse.csr_matrix | None = None
        self.neighbor_idx_: np.ndarray | None = None
        self.neighbor_sim_: np.ndarray | None = None

    def fit(self, X_content: sparse.csr_matrix, precompute_neighbors: bool = True) -> "ContentBasedRecommender":
        self.X_content_ = normalize(X_content.tocsr(), norm="l2", axis=1).astype(np.float32)
        if precompute_neighbors:
            self._build_topk_neighbors()
        return self

    def _build_topk_neighbors(self) -> None:
        assert self.X_content_ is not None
        n_items = self.X_content_.shape[0]
        k = min(self.top_k_neighbors, n_items - 1)
        Xt = self.X_content_.T.tocsr()

        neighbor_idx = np.full((n_items, k), -1, dtype=np.int32)
        neighbor_sim = np.zeros((n_items, k), dtype=np.float32)

        for start in range(0, n_items, self.batch_size):
            end = min(start + self.batch_size, n_items)
            # Chunked dense result: (512, 87585) float32 ~= 179 MB peak
            sims = (self.X_content_[start:end] @ Xt).toarray()
            row_arange = np.arange(end - start)
            sims[row_arange, start + row_arange] = -1.0  # exclude self

            part = np.argpartition(-sims, kth=k, axis=1)[:, :k]
            part_scores = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top_idx = np.take_along_axis(part, order, axis=1)
            top_sim = np.take_along_axis(part_scores, order, axis=1)

            valid = top_sim > 0.0
            neighbor_idx[start:end] = np.where(valid, top_idx, -1).astype(np.int32)
            neighbor_sim[start:end] = np.where(valid, top_sim, 0.0).astype(np.float32)

            if end % (self.batch_size * 25) == 0 or end == n_items:
                logger.info("Content top-K neighbors: %d / %d movies", end, n_items)

        self.neighbor_idx_ = neighbor_idx
        self.neighbor_sim_ = neighbor_sim

    def get_similar(
        self,
        m_idx: int,
        k: int = 10,
        exclude_indices: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-K similar movies for a given catalog index."""
        if self.X_content_ is None:
            raise RuntimeError("ContentBasedRecommender is not fitted.")

        # Fast path using precomputed neighbors when enough entries exist
        if self.neighbor_idx_ is not None and self.neighbor_sim_ is not None and not exclude_indices and k <= self.top_k_neighbors:
            ids = self.neighbor_idx_[m_idx, :k]
            sims = self.neighbor_sim_[m_idx, :k]
            valid = ids >= 0
            return ids[valid], sims[valid]

        # Exact full-catalog fallback for larger k or filtered exclusions
        sims = (self.X_content_[m_idx] @ self.X_content_.T).toarray().ravel()
        sims[m_idx] = -1.0
        if exclude_indices:
            for ex in exclude_indices:
                if 0 <= ex < len(sims):
                    sims[ex] = -1.0

        k_eff = min(k, len(sims) - 1)
        part = np.argpartition(-sims, kth=k_eff)[:k_eff]
        part_scores = sims[part]
        order = np.argsort(-part_scores)
        top_idx = part[order]
        top_sim = part_scores[order]
        valid = top_sim > 0.0
        return top_idx[valid].astype(np.int32), top_sim[valid].astype(np.float32)

    def build_user_profile(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
    ) -> np.ndarray | None:
        """Build a normalized user content vector from rated movie indices & ratings."""
        if self.X_content_ is None or len(item_indices) == 0:
            return None

        # Prefer positively rated movies; if a user only has lower ratings, gently fall back to all >= 3.0
        pos_mask = ratings >= self.min_positive_rating
        if not np.any(pos_mask):
            pos_mask = ratings >= 3.0
        if not np.any(pos_mask):
            return None

        sel_items = item_indices[pos_mask]
        # Shift weight so 5.0 stars carries ~2x the weight of 4.0 stars
        weights = (ratings[pos_mask] - 2.5).astype(np.float32)
        profile = weights @ self.X_content_[sel_items]
        profile_arr = np.asarray(profile).ravel().astype(np.float32)
        norm = float(np.linalg.norm(profile_arr))
        if norm <= 1e-8:
            return None
        return profile_arr / norm

    def score_user_items(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
    ) -> np.ndarray:
        """Score all catalog movies by cosine similarity to the user's TF-IDF profile."""
        if self.X_content_ is None:
            raise RuntimeError("ContentBasedRecommender is not fitted.")
        profile = self.build_user_profile(item_indices, ratings)
        if profile is None:
            return np.zeros(self.X_content_.shape[0], dtype=np.float32)
        return np.asarray(self.X_content_.dot(profile)).ravel().astype(np.float32)

    def recommend_for_history(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        k: int = 10,
        exclude_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-K personalized content-based recommendations from user history."""
        scores = self.score_user_items(item_indices, ratings)
        if exclude_indices is not None and len(exclude_indices) > 0:
            scores[exclude_indices] = -np.inf
        k_eff = min(k, len(scores))
        part = np.argpartition(-scores, kth=k_eff)[:k_eff]
        part_scores = scores[part]
        order = np.argsort(-part_scores)
        return part[order].astype(np.int32), part_scores[order].astype(np.float32)

    def compute_list_diversity(self, item_indices: np.ndarray) -> float:
        """Intra-List Diversity = 1 - average pairwise cosine similarity of a top-K list."""
        if self.X_content_ is None or len(item_indices) < 2:
            return 0.0
        sub = self.X_content_[item_indices]
        sim_mat = (sub @ sub.T).toarray()
        k = len(item_indices)
        upper = sim_mat[np.triu_indices(k, k=1)]
        return float(1.0 - np.mean(upper))

    @staticmethod
    def explain_overlap(
        seed_genres: str,
        cand_genres: str,
        seed_tags: str,
        cand_tags: str,
        max_tags: int = 4,
    ) -> dict[str, list[str]]:
        """Return exact shared genres and tags between two movies (no fabricated reasons)."""
        sg = {g for g in seed_genres.split("|") if g}
        cg = {g for g in cand_genres.split("|") if g}
        st = {t for t in seed_tags.split("|") if t}
        ct = {t for t in cand_tags.split("|") if t}
        return {
            "shared_genres": sorted(sg & cg),
            "shared_tags": sorted(st & ct)[:max_tags],
        }

    def save_neighbors(self, out_dir: Path) -> None:
        if self.neighbor_idx_ is None or self.neighbor_sim_ is None:
            raise RuntimeError("No precomputed neighbors to save.")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "content_neighbors.npz",
            neighbor_idx=self.neighbor_idx_,
            neighbor_sim=self.neighbor_sim_,
            top_k=np.array([self.top_k_neighbors], dtype=np.int32),
        )

    @classmethod
    def load(
        cls,
        X_content: sparse.csr_matrix,
        neighbors_path: Path | None = None,
    ) -> "ContentBasedRecommender":
        obj = cls()
        obj.X_content_ = normalize(X_content.tocsr(), norm="l2", axis=1).astype(np.float32)
        if neighbors_path is not None and neighbors_path.exists():
            data = np.load(neighbors_path)
            obj.neighbor_idx_ = data["neighbor_idx"]
            obj.neighbor_sim_ = data["neighbor_sim"]
            obj.top_k_neighbors = int(data["top_k"][0])
        return obj
