"""Sparse Item-Based Collaborative Filtering with shrinkage & user-activity dampening."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


class ItemCFRecommender:
    """Computes top-K sparse item-item similarities from positive user-item ratings.

    Key engineering choices for MovieLens 32M:
    1. Only computes similarities among items with >= `min_item_ratings` train interactions
       (filters ultra-sparse tail movies where co-occurrence is pure noise while retaining
       >99% of rating volume).
    2. Applies inverse-log user-activity dampening (1 / sqrt(log1p(user_degree))) so power
       users who rated 10,000+ movies do not dominate cosine similarity.
    3. Applies co-occurrence shrinkage: sim_adj = sim * (n_ij / (n_ij + shrinkage)).
    4. Stores only top-K neighbors per active item as a sparse CSR matrix (~15–30 MB),
       enabling sub-millisecond personalized scoring via vector-matrix multiply.
    """

    def __init__(
        self,
        top_k: int = 50,
        min_item_ratings: int = 20,
        min_positive_rating: float = 3.5,
        shrinkage: float = 25.0,
        batch_size: int = 256,
    ) -> None:
        self.top_k = int(top_k)
        self.min_item_ratings = int(min_item_ratings)
        self.min_positive_rating = float(min_positive_rating)
        self.shrinkage = float(shrinkage)
        self.batch_size = int(batch_size)
        self.n_movies_: int = 0
        self.active_items_: np.ndarray | None = None
        self.sim_matrix_: sparse.csr_matrix | None = None

    def fit(self, train_csr: sparse.csr_matrix) -> "ItemCFRecommender":
        n_users, n_movies = train_csr.shape
        self.n_movies_ = n_movies

        # Filter to items with enough train interactions for reliable CF statistics
        csc_full = train_csr.tocsc()
        item_counts = np.diff(csc_full.indptr)
        active_items = np.flatnonzero(item_counts >= self.min_item_ratings).astype(np.int32)
        n_active = len(active_items)
        logger.info(
            "ItemCF active items: %d / %d (min_item_ratings=%d)",
            n_active,
            n_movies,
            self.min_item_ratings,
        )

        # Extract positive-preference matrix on active items (shift so 4.0 > 3.5 > unrated)
        sub_csr = train_csr[:, active_items].tocsr().astype(np.float32)
        # Keep ratings >= min_positive_rating as positive signal weighted by (r - 2.5)
        data = sub_csr.data
        pos_mask = data >= self.min_positive_rating
        sub_csr.data = np.where(pos_mask, data - 2.5, 0.0).astype(np.float32)
        sub_csr.eliminate_zeros()

        # Binary incidence matrix for exact co-occurrence shrinkage counts
        bin_csr = sub_csr.copy()
        bin_csr.data = np.ones_like(bin_csr.data, dtype=np.float32)

        # User-activity dampening (IUF-like): prevents mega-raters from dominating dot products
        user_deg = np.diff(bin_csr.indptr).astype(np.float32)
        user_weight = np.zeros(n_users, dtype=np.float32)
        has_deg = user_deg > 0
        user_weight[has_deg] = 1.0 / np.sqrt(np.log1p(user_deg[has_deg]))
        W = sparse.diags(user_weight, format="csr", dtype=np.float32)
        weighted_csr = W @ sub_csr

        # L2-normalize item columns (in CSC for fast column scaling & batching)
        item_mat = weighted_csr.tocsc()
        col_sq = np.asarray(item_mat.multiply(item_mat).sum(axis=0)).ravel()
        col_norms = np.sqrt(col_sq).astype(np.float32)
        inv_norms = np.zeros_like(col_norms)
        nz = col_norms > 1e-8
        inv_norms[nz] = 1.0 / col_norms[nz]
        item_mat = item_mat @ sparse.diags(inv_norms, format="csc", dtype=np.float32)

        # Precompute transpose slices (active_items x users) in CSR for fast batch matmul
        item_rows = item_mat.T.tocsr()
        bin_cols = bin_csr.tocsc()
        bin_rows = bin_cols.T.tocsr()
        del sub_csr, weighted_csr, bin_csr, csc_full

        k = min(self.top_k, n_active - 1)
        row_list: list[np.ndarray] = []
        col_list: list[np.ndarray] = []
        val_list: list[np.ndarray] = []

        for start in range(0, n_active, self.batch_size):
            end = min(start + self.batch_size, n_active)
            # Cosine similarity batch: (B, n_active) float32 (~25-35 MB)
            sim_batch = (item_rows[start:end] @ item_mat).toarray()
            if self.shrinkage > 0.0:
                cooc_batch = (bin_rows[start:end] @ bin_cols).toarray()
                sim_batch *= cooc_batch / (cooc_batch + self.shrinkage)
                del cooc_batch

            r_ar = np.arange(end - start)
            sim_batch[r_ar, start + r_ar] = -1.0  # exclude self

            part = np.argpartition(-sim_batch, kth=k, axis=1)[:, :k]
            part_scores = np.take_along_axis(sim_batch, part, axis=1)
            valid = part_scores > 1e-5

            rr, cc = np.nonzero(valid)
            row_list.append(active_items[start + rr])
            col_list.append(active_items[part[rr, cc]])
            val_list.append(part_scores[rr, cc].astype(np.float32))

            if end % (self.batch_size * 20) == 0 or end == n_active:
                logger.info("ItemCF top-K similarities: %d / %d active items", end, n_active)

        all_rows = np.concatenate(row_list)
        all_cols = np.concatenate(col_list)
        all_vals = np.concatenate(val_list)

        self.active_items_ = active_items
        self.sim_matrix_ = sparse.csr_matrix(
            (all_vals, (all_rows, all_cols)),
            shape=(n_movies, n_movies),
            dtype=np.float32,
        )
        self.sim_matrix_.sort_indices()
        logger.info(
            "Built ItemCF sparse matrix: shape=%s, nnz=%d (~%.1f MB)",
            self.sim_matrix_.shape,
            self.sim_matrix_.nnz,
            (all_rows.nbytes + all_cols.nbytes + all_vals.nbytes) / 1024**2,
        )
        return self

    def score_user_items(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
    ) -> np.ndarray:
        """Score all catalog movies from a user's rated history via sparse multiply.

        Works equally well for historical MovieLens users AND new app users whose
        fresh ratings are passed in dynamically (no retraining needed).
        """
        if self.sim_matrix_ is None:
            raise RuntimeError("ItemCFRecommender is not fitted.")
        if len(item_indices) == 0:
            return np.zeros(self.n_movies_, dtype=np.float32)

        pos_mask = ratings >= self.min_positive_rating
        if not np.any(pos_mask):
            return np.zeros(self.n_movies_, dtype=np.float32)

        sel_items = item_indices[pos_mask]
        weights = (ratings[pos_mask] - 2.5).astype(np.float32)
        scores = np.asarray(weights @ self.sim_matrix_[sel_items]).ravel().astype(np.float32)
        # Normalize lightly by total positive weight so scores are comparable across users
        w_sum = float(np.sum(np.abs(weights)))
        if w_sum > 0:
            scores /= w_sum
        return scores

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
        part_scores = scores[part]
        order = np.argsort(-part_scores)
        top_idx = part[order]
        top_sim = part_scores[order]
        valid = np.isfinite(top_sim) & (top_sim > 0)
        return top_idx[valid].astype(np.int32), top_sim[valid].astype(np.float32)

    def get_similar(
        self,
        m_idx: int,
        k: int = 10,
        exclude_indices: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-K co-rated collaborative neighbors for a movie."""
        if self.sim_matrix_ is None:
            raise RuntimeError("ItemCFRecommender is not fitted.")
        row = self.sim_matrix_.getrow(m_idx)
        if row.nnz == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        ids = row.indices
        sims = row.data
        if exclude_indices:
            keep = np.array([int(i) not in exclude_indices for i in ids], dtype=bool)
            ids = ids[keep]
            sims = sims[keep]
        order = np.argsort(-sims)[:k]
        return ids[order].astype(np.int32), sims[order].astype(np.float32)

    def find_top_seed_movies(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        target_m_idx: int,
        max_seeds: int = 2,
    ) -> list[tuple[int, float]]:
        """Identify which positively rated movies contributed most to recommending target."""
        if self.sim_matrix_ is None or len(item_indices) == 0:
            return []
        pos_mask = ratings >= self.min_positive_rating
        if not np.any(pos_mask):
            return []
        sel_items = item_indices[pos_mask]
        weights = (ratings[pos_mask] - 2.5).astype(np.float32)
        # Extract target column similarities against user's rated movies
        col_sims = self.sim_matrix_[sel_items, target_m_idx].toarray().ravel()
        contrib = col_sims * weights
        nz = np.flatnonzero(contrib > 0)
        if len(nz) == 0:
            return []
        order = nz[np.argsort(-contrib[nz])[:max_seeds]]
        return [(int(sel_items[i]), float(contrib[i])) for i in order]

    def save(self, path: Path) -> None:
        if self.sim_matrix_ is None or self.active_items_ is None:
            raise RuntimeError("ItemCFRecommender must be fitted before saving.")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            data=self.sim_matrix_.data,
            indices=self.sim_matrix_.indices,
            indptr=self.sim_matrix_.indptr,
            shape=np.array(self.sim_matrix_.shape, dtype=np.int32),
            active_items=self.active_items_,
            params=np.array(
                [self.top_k, self.min_item_ratings, self.min_positive_rating, self.shrinkage],
                dtype=np.float32,
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "ItemCFRecommender":
        z = np.load(path)
        params = z["params"]
        obj = cls(
            top_k=int(params[0]),
            min_item_ratings=int(params[1]),
            min_positive_rating=float(params[2]),
            shrinkage=float(params[3]),
        )
        shape = tuple(int(x) for x in z["shape"])
        obj.n_movies_ = shape[0]
        obj.sim_matrix_ = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape, dtype=np.float32)
        obj.active_items_ = z["active_items"]
        return obj
