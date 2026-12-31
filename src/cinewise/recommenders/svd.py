"""Sparse TruncatedSVD collaborative filtering with online user fold-in."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

logger = logging.getLogger(__name__)


class TruncatedSVDRecommender:
    """Latent-factor collaborative filtering using sklearn's sparse TruncatedSVD.

    Engineering choices for MovieLens 32M:
    1. Fits strictly on sparse CSR matrices (zero dense matrix conversion).
    2. Applies user-activity dampening (`1 / sqrt(log1p(degree))`) and positive-
       preference weighting (`rating - 2.5` for `rating >= min_positive_rating`)
       so implicit zeros stay zero in CSR format.
    3. Stores only item latent factors `V` (`n_movies x n_components`, float32)
       and singular values `S`, keeping the model compact (~15-25 MB uncompressed,
       smaller compressed) while supporting instant online fold-in for new users:
           u_latent = (w_hist @ V_hist) / (S + eps)   [or unweighted V_hist]
           scores   = V @ u_latent
       Because `u_latent` is computed from rated items at request time, brand-new
       users get SVD recommendations immediately without retraining.
    """

    def __init__(
        self,
        n_components: int = 64,
        min_item_ratings: int = 20,
        min_positive_rating: float = 3.5,
        random_state: int = 42,
        n_iter: int = 5,
    ) -> None:
        self.n_components = int(n_components)
        self.min_item_ratings = int(min_item_ratings)
        self.min_positive_rating = float(min_positive_rating)
        self.random_state = int(random_state)
        self.n_iter = int(n_iter)

        self.n_movies_: int = 0
        self.active_items_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None  # (n_movies, k) float32
        self.singular_values_: np.ndarray | None = None  # (k,) float32
        self.explained_variance_ratio_sum_: float = 0.0

    def fit(self, train_csr: sparse.csr_matrix) -> "TruncatedSVDRecommender":
        n_users, n_movies = train_csr.shape
        self.n_movies_ = n_movies

        csc = train_csr.tocsc()
        item_counts = np.diff(csc.indptr)
        active_items = np.flatnonzero(item_counts >= self.min_item_ratings).astype(np.int32)
        del csc
        n_active = len(active_items)

        k_eff = min(self.n_components, n_active - 1, n_users - 1)
        if k_eff < 1:
            raise ValueError("Not enough active users/items to fit TruncatedSVD.")

        # Build sparse positive-preference sub-matrix (no dense conversion!)
        sub = train_csr[:, active_items].tocsr().astype(np.float32)
        pos_mask = sub.data >= self.min_positive_rating
        sub.data = np.where(pos_mask, sub.data - 2.5, 0.0).astype(np.float32)
        sub.eliminate_zeros()

        # Mild user-activity dampening so 30K-rating power users don't dominate SVD axes
        user_deg = np.diff(sub.indptr).astype(np.float32)
        user_w = np.zeros(n_users, dtype=np.float32)
        has_deg = user_deg > 0
        user_w[has_deg] = 1.0 / np.sqrt(np.log1p(user_deg[has_deg]))
        W = sparse.diags(user_w, format="csr", dtype=np.float32)
        sub = (W @ sub).tocsr().astype(np.float32)

        logger.info(
            "Fitting TruncatedSVD(k=%d, active_items=%d/%d, nnz=%d)...",
            k_eff,
            n_active,
            n_movies,
            sub.nnz,
        )
        svd = TruncatedSVD(
            n_components=k_eff,
            n_iter=self.n_iter,
            random_state=self.random_state,
            algorithm="randomized",
        )
        svd.fit(sub)

        # Store full catalog-aligned item factors (active items populated, cold items = 0)
        # Note: components_ has shape (k, n_active); transpose -> (n_active, k)
        V_active = svd.components_.T.astype(np.float32)
        # Scale gently by sqrt(singular_values) for balanced dot-product magnitudes
        s_vals = svd.singular_values_.astype(np.float32)
        # Also normalize rows only at cosine/query time; raw V keeps popularity signal natural
        V_full = np.zeros((n_movies, k_eff), dtype=np.float32)
        V_full[active_items] = V_active

        self.active_items_ = active_items
        self.item_factors_ = V_full
        self.singular_values_ = s_vals
        self.explained_variance_ratio_sum_ = float(svd.explained_variance_ratio_.sum())

        logger.info(
            "Fitted TruncatedSVD: shape=%s, explained_var=%.4f (~%.1f MB RAM)",
            V_full.shape,
            self.explained_variance_ratio_sum_,
            V_full.nbytes / 1024**2,
        )
        return self

    def score_user_items(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
    ) -> np.ndarray:
        """Fold in a user's ratings in latent space and score all catalog items."""
        if self.item_factors_ is None or self.singular_values_ is None:
            raise RuntimeError("TruncatedSVDRecommender must be fitted before scoring.")
        if len(item_indices) == 0:
            return np.zeros(self.n_movies_, dtype=np.float32)

        pos_mask = ratings >= self.min_positive_rating
        if not np.any(pos_mask):
            return np.zeros(self.n_movies_, dtype=np.float32)

        sel = item_indices[pos_mask]
        weights = (ratings[pos_mask] - 2.5).astype(np.float32)
        w_sum = float(np.sum(np.abs(weights)))
        if w_sum <= 1e-8:
            return np.zeros(self.n_movies_, dtype=np.float32)

        # User latent projection: R_u @ V^T -> weighted sum of item vectors
        u_vec = (weights @ self.item_factors_[sel]) / w_sum
        scores = self.item_factors_ @ u_vec
        return np.maximum(scores, 0.0).astype(np.float32)

    def recommend_for_history(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        k: int = 10,
        exclude_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score_user_items(item_indices, ratings)
        if exclude_indices is not None and len(exclude_indices) > 0:
            scores[exclude_indices] = -np.inf
        k_eff = min(k, len(scores))
        part = np.argpartition(-scores, kth=k_eff)[:k_eff]
        order = np.argsort(-scores[part])
        top_idx = part[order]
        top_sc = scores[top_idx]
        valid = np.isfinite(top_sc) & (top_sc > 0)
        return top_idx[valid].astype(np.int32), top_sc[valid].astype(np.float32)

    def get_similar(
        self,
        m_idx: int,
        k: int = 10,
        exclude_indices: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.item_factors_ is None:
            raise RuntimeError("TruncatedSVDRecommender must be fitted before querying.")
        target = self.item_factors_[m_idx]
        t_norm = float(np.linalg.norm(target))
        if t_norm <= 1e-8:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        norms = np.linalg.norm(self.item_factors_, axis=1)
        denom = np.maximum(norms * t_norm, 1e-8)
        sims = (self.item_factors_ @ target) / denom
        sims[m_idx] = -1.0
        if exclude_indices:
            for ex in exclude_indices:
                if 0 <= ex < len(sims):
                    sims[ex] = -1.0
        k_eff = min(k, len(sims) - 1)
        part = np.argpartition(-sims, kth=k_eff)[:k_eff]
        order = np.argsort(-sims[part])
        top_idx = part[order]
        top_sim = sims[top_idx]
        valid = top_sim > 0
        return top_idx[valid].astype(np.int32), top_sim[valid].astype(np.float32)

    def save(self, path: Path) -> None:
        if self.item_factors_ is None or self.singular_values_ is None or self.active_items_ is None:
            raise RuntimeError("TruncatedSVDRecommender must be fitted before saving.")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save only active item rows to keep disk artifact small (~5 MB instead of ~22 MB)
        np.savez_compressed(
            path,
            active_items=self.active_items_,
            active_factors=self.item_factors_[self.active_items_].astype(np.float16),
            singular_values=self.singular_values_,
            n_movies=np.array([self.n_movies_], dtype=np.int32),
            explained_var=np.array([self.explained_variance_ratio_sum_], dtype=np.float32),
            params=np.array(
                [self.n_components, self.min_item_ratings, self.min_positive_rating, self.random_state],
                dtype=np.float32,
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "TruncatedSVDRecommender":
        z = np.load(path)
        params = z["params"]
        obj = cls(
            n_components=int(params[0]),
            min_item_ratings=int(params[1]),
            min_positive_rating=float(params[2]),
            random_state=int(params[3]),
        )
        n_movies = int(z["n_movies"][0])
        active_items = z["active_items"].astype(np.int32)
        active_factors = z["active_factors"].astype(np.float32)
        V_full = np.zeros((n_movies, active_factors.shape[1]), dtype=np.float32)
        V_full[active_items] = active_factors

        obj.n_movies_ = n_movies
        obj.active_items_ = active_items
        obj.item_factors_ = V_full
        obj.singular_values_ = z["singular_values"].astype(np.float32)
        obj.explained_variance_ratio_sum_ = float(z["explained_var"][0])
        return obj
