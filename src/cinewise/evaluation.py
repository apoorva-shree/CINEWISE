"""Unified full-catalog ranking & catalog-level evaluation metrics.

Prioritizes the metrics selected for CINEWISE:
- Precision@K
- Recall@K
- NDCG@K
- Catalog Coverage@K
- Diversity@K (Intra-List Diversity in TF-IDF content space)
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from scipy import sparse

from cinewise.recommenders.content import ContentBasedRecommender


def precision_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if int(item) in relevant)
    return hits / k


def recall_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if int(item) in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    top = recommended[:k]
    dcg = 0.0
    for rank, item in enumerate(top):
        if int(item) in relevant:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 2.0) for r in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_recommender(
    name: str,
    score_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    train_csr: sparse.csr_matrix,
    target_csr: sparse.csr_matrix,
    eval_users: np.ndarray,
    extra_mask_csr: sparse.csr_matrix | None = None,
    k: int = 10,
    relevance_threshold: float = 4.0,
    content_model: ContentBasedRecommender | None = None,
    diversity_sample_size: int = 500,
    n_train_active_items: int | None = None,
) -> dict:
    """Evaluate a scoring function using full-catalog ranking (seen items masked).

    Args:
        score_fn: callable `(item_indices, ratings) -> scores[n_catalog_movies]`.
        extra_mask_csr: optional matrix of additional items to mask (e.g., val items
            when evaluating on held-out test).
    """
    n_catalog = train_csr.shape[1]
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    diversities: list[float] = []
    seen_recommended: set[int] = set()

    t0 = time.perf_counter()
    for i, u_idx in enumerate(eval_users):
        u = int(u_idx)
        tr_row = train_csr.getrow(u)
        hist_items = tr_row.indices
        hist_ratings = tr_row.data

        tgt_row = target_csr.getrow(u)
        relevant = {
            int(m) for m, r in zip(tgt_row.indices, tgt_row.data) if r >= relevance_threshold
        }
        if not relevant:
            continue

        scores = score_fn(hist_items, hist_ratings).copy()
        if len(hist_items) > 0:
            scores[hist_items] = -np.inf
        if extra_mask_csr is not None:
            ex_row = extra_mask_csr.getrow(u)
            if ex_row.nnz > 0:
                scores[ex_row.indices] = -np.inf

        k_eff = min(k, n_catalog)
        part = np.argpartition(-scores, kth=k_eff)[:k_eff]
        top_k = part[np.argsort(-scores[part])]

        seen_recommended.update(int(x) for x in top_k)
        precisions.append(precision_at_k(top_k, relevant, k))
        recalls.append(recall_at_k(top_k, relevant, k))
        ndcgs.append(ndcg_at_k(top_k, relevant, k))

        if content_model is not None and i < diversity_sample_size:
            diversities.append(content_model.compute_list_diversity(top_k))

    elapsed = time.perf_counter() - t0
    n_eval = len(precisions)
    result = {
        "model": name,
        "k": k,
        "n_eval_users": n_eval,
        "precision_at_k": round(float(np.mean(precisions)), 5) if n_eval else 0.0,
        "recall_at_k": round(float(np.mean(recalls)), 5) if n_eval else 0.0,
        "ndcg_at_k": round(float(np.mean(ndcgs)), 5) if n_eval else 0.0,
        "catalog_coverage": round(len(seen_recommended) / n_catalog, 5),
        "unique_items_recommended": len(seen_recommended),
        "diversity_at_k": round(float(np.mean(diversities)), 5) if diversities else None,
        "eval_seconds": round(elapsed, 2),
        "ms_per_user": round((elapsed / n_eval) * 1000, 3) if n_eval else 0.0,
    }
    if n_train_active_items:
        result["active_catalog_coverage"] = round(len(seen_recommended) / n_train_active_items, 5)
    return result
