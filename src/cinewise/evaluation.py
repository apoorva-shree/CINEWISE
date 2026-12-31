"""Unified full-catalog ranking, statistical significance, and catalog metrics.

Metrics:
- Precision@K (aggregate + per-user)
- Recall@K (aggregate + per-user)
- NDCG@K (aggregate + per-user)
- Hit Rate@K (aggregate + per-user)
- Intra-List Diversity@K (in TF-IDF content space)
- Novelty@K (mean self-information: -log2(p(item)))
- Catalog Coverage (+ active catalog coverage & concentration diagnosis)
- Bootstrap confidence intervals & paired bootstrap significance test
- Activity-tier breakdown (low / moderate / high rating history)
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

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


def hit_rate_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    return 1.0 if any(int(item) in relevant for item in recommended[:k]) else 0.0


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


def novelty_at_k(
    recommended: np.ndarray,
    item_probs: np.ndarray,
    k: int,
) -> float:
    """Mean self-information `-log2(p(i))` across recommended top-K items.

    Higher novelty means the model surfaces less-popular (more surprising) items.
    """
    if k <= 0 or len(recommended) == 0:
        return 0.0
    top = recommended[:k]
    probs = np.maximum(item_probs[top], 1e-12)
    return float(np.mean(-np.log2(probs)))


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Non-parametric bootstrap confidence interval for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = float(arr.mean())
    if len(arr) == 1:
        return {"mean": round(mean_val, 5), "ci_low": round(mean_val, 5), "ci_high": round(mean_val, 5)}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(boot_means, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return {
        "mean": round(mean_val, 5),
        "ci_low": round(float(lo), 5),
        "ci_high": round(float(hi), 5),
    }


def paired_bootstrap_test(
    scores_a: np.ndarray | list[float],
    scores_b: np.ndarray | list[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test comparing `scores_b - scores_a` across identical users."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired arrays must have identical length.")
    if len(a) == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "win_rate_b": 0.0, "tie_rate": 0.0}

    diff = b - a
    obs_mean = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(boot_means, [alpha * 100.0, (1.0 - alpha) * 100.0])

    # Two-sided bootstrap p-value around zero difference
    centered = boot_means - obs_mean
    p_val = float(np.mean(np.abs(centered) >= abs(obs_mean)))
    return {
        "mean_diff": round(obs_mean, 5),
        "ci_low": round(float(lo), 5),
        "ci_high": round(float(hi), 5),
        "p_value": round(p_val, 5),
        "win_rate_b": round(float(np.mean(diff > 0)), 4),
        "win_rate_a": round(float(np.mean(diff < 0)), 4),
        "tie_rate": round(float(np.mean(diff == 0)), 4),
    }


def breakdown_by_activity(
    per_user: dict[str, np.ndarray],
    low_max: int = 50,
    high_min: int = 150,
) -> dict[str, dict[str, Any]]:
    """Slice per-user metrics into Low / Moderate / High history-length cohorts."""
    hist = per_user["history_len"]
    cohorts = {
        f"low (<={low_max})": hist <= low_max,
        f"moderate ({low_max + 1}-{high_min - 1})": (hist > low_max) & (hist < high_min),
        f"high (>={high_min})": hist >= high_min,
    }
    out: dict[str, dict[str, Any]] = {}
    for label, mask in cohorts.items():
        n = int(mask.sum())
        if n == 0:
            out[label] = {"n_users": 0}
            continue
        out[label] = {
            "n_users": n,
            "precision_at_k": round(float(per_user["precision"][mask].mean()), 5),
            "recall_at_k": round(float(per_user["recall"][mask].mean()), 5),
            "ndcg_at_k": round(float(per_user["ndcg"][mask].mean()), 5),
            "hit_rate_at_k": round(float(per_user["hit_rate"][mask].mean()), 5),
            "novelty_at_k": round(float(per_user["novelty"][mask].mean()), 5),
        }
    return out


def diagnose_coverage(
    rec_counter: Counter[int],
    item_counts: np.ndarray,
    n_catalog: int,
) -> dict[str, Any]:
    """Quantify recommendation concentration & popularity bias to explain coverage."""
    total_slots = sum(rec_counter.values())
    if total_slots == 0:
        return {}
    most_common = rec_counter.most_common()
    top10_share = sum(c for _, c in most_common[:10]) / total_slots
    top50_share = sum(c for _, c in most_common[:50]) / total_slots
    top100_share = sum(c for _, c in most_common[:100]) / total_slots

    rec_item_ids = np.array(list(rec_counter.keys()), dtype=np.int32)
    rec_item_votes = item_counts[rec_item_ids]
    # Weighted mean vote count across recommendation impressions
    weights = np.array(list(rec_counter.values()), dtype=np.float64)
    weighted_mean_votes = float(np.average(rec_item_votes, weights=weights))
    unique_median_votes = float(np.median(rec_item_votes))
    catalog_median_votes = float(np.median(item_counts[item_counts > 0])) if np.any(item_counts > 0) else 0.0

    return {
        "unique_items": len(rec_counter),
        "catalog_coverage": round(len(rec_counter) / n_catalog, 5),
        "total_impressions": total_slots,
        "top_10_items_share": round(top10_share, 4),
        "top_50_items_share": round(top50_share, 4),
        "top_100_items_share": round(top100_share, 4),
        "recommended_weighted_mean_votes": round(weighted_mean_votes, 1),
        "recommended_unique_median_votes": round(unique_median_votes, 1),
        "catalog_active_median_votes": round(catalog_median_votes, 1),
        "recommended_lt_100_votes": int(np.sum(rec_item_votes < 100)),
        "recommended_ge_1000_votes": int(np.sum(rec_item_votes >= 1000)),
    }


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
    item_counts: np.ndarray | None = None,
    return_per_user: bool = False,
    compute_ci: bool = False,
    activity_low_max: int = 50,
    activity_high_min: int = 150,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray], Counter[int]]:
    """Evaluate a scoring function using full-catalog ranking (seen items masked)."""
    n_catalog = train_csr.shape[1]
    if item_counts is None:
        item_counts = np.diff(train_csr.tocsc().indptr).astype(np.float64)
    else:
        item_counts = np.asarray(item_counts, dtype=np.float64)
    total_ratings = max(float(item_counts.sum()), 1.0)
    item_probs = np.maximum(item_counts, 1.0) / total_ratings

    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    hit_rates: list[float] = []
    novelties: list[float] = []
    hist_lens: list[int] = []
    diversities: list[float] = []
    rec_counter: Counter[int] = Counter()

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

        for x in top_k:
            rec_counter[int(x)] += 1
        precisions.append(precision_at_k(top_k, relevant, k))
        recalls.append(recall_at_k(top_k, relevant, k))
        ndcgs.append(ndcg_at_k(top_k, relevant, k))
        hit_rates.append(hit_rate_at_k(top_k, relevant, k))
        novelties.append(novelty_at_k(top_k, item_probs, k))
        hist_lens.append(int(len(hist_items)))

        if content_model is not None and i < diversity_sample_size:
            diversities.append(content_model.compute_list_diversity(top_k))

    elapsed = time.perf_counter() - t0
    n_eval = len(precisions)

    per_user = {
        "precision": np.array(precisions, dtype=np.float64),
        "recall": np.array(recalls, dtype=np.float64),
        "ndcg": np.array(ndcgs, dtype=np.float64),
        "hit_rate": np.array(hit_rates, dtype=np.float64),
        "novelty": np.array(novelties, dtype=np.float64),
        "history_len": np.array(hist_lens, dtype=np.int32),
    }

    result: dict[str, Any] = {
        "model": name,
        "k": k,
        "n_eval_users": n_eval,
        "precision_at_k": round(float(per_user["precision"].mean()), 5) if n_eval else 0.0,
        "recall_at_k": round(float(per_user["recall"].mean()), 5) if n_eval else 0.0,
        "ndcg_at_k": round(float(per_user["ndcg"].mean()), 5) if n_eval else 0.0,
        "hit_rate_at_k": round(float(per_user["hit_rate"].mean()), 5) if n_eval else 0.0,
        "novelty_at_k": round(float(per_user["novelty"].mean()), 5) if n_eval else 0.0,
        "catalog_coverage": round(len(rec_counter) / n_catalog, 5),
        "unique_items_recommended": len(rec_counter),
        "diversity_at_k": round(float(np.mean(diversities)), 5) if diversities else None,
        "eval_seconds": round(elapsed, 2),
        "ms_per_user": round((elapsed / n_eval) * 1000, 3) if n_eval else 0.0,
    }
    if n_train_active_items:
        result["active_catalog_coverage"] = round(len(rec_counter) / n_train_active_items, 5)
    if compute_ci and n_eval > 0:
        result["precision_ci95"] = bootstrap_ci(per_user["precision"], n_boot=1000, seed=42)
        result["ndcg_ci95"] = bootstrap_ci(per_user["ndcg"], n_boot=1000, seed=42)
        result["hit_rate_ci95"] = bootstrap_ci(per_user["hit_rate"], n_boot=1000, seed=42)
        result["by_activity"] = breakdown_by_activity(per_user, low_max=activity_low_max, high_min=activity_high_min)
        result["coverage_diagnosis"] = diagnose_coverage(rec_counter, item_counts, n_catalog)

    if return_per_user:
        return result, per_user, rec_counter
    return result
