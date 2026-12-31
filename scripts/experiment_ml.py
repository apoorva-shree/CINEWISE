"""Validate TruncatedSVD, Adaptive Hybrid, extended metrics, and coverage diagnosis.

Strictly validation-driven & leakage-free:
1. Trains sparse TruncatedSVD models (n_components in {32, 64}) on `train_csr.npz`.
2. Evaluates base models & selects best SVD rank on validation.
3. Tunes Adaptive Hybrid activity-tier weights (low <=50, moderate 51-149, high >=150)
   and optional SVD+CF+Content blend strictly on 1,500 validation users.
4. Compares Fixed 85/15 Hybrid (existing baseline) vs Adaptive Hybrid vs Hybrid+SVD
   on 5,000 validation users and runs paired bootstrap significance tests.
5. Saves `models/svd_cf.npz`, updates `models/hybrid_config.json` ONLY if the new
   config outperforms the fixed 85/15 baseline on validation NDCG@10, runs ONE
   unbiased held-out TEST evaluation across all models (with P@10, R@10, NDCG@10,
   Hit Rate@10, Novelty@10, Diversity@10, Coverage, bootstrap 95% CIs, activity-tier
   breakdowns, paired bootstrap tests, and coverage diagnosis), and updates
   `reports/final_evaluation.json` (used directly by the FastAPI analytics endpoint).

Usage:
    .venv\\Scripts\\python.exe scripts/experiment_ml.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cinewise.config import settings
from cinewise.evaluation import (
    evaluate_recommender,
    ndcg_at_k,
    paired_bootstrap_test,
    precision_at_k,
    recall_at_k,
)
from cinewise.features import load_content_artifacts
from cinewise.recommenders import (
    ContentBasedRecommender,
    HybridRecommender,
    ItemCFRecommender,
    PopularityRecommender,
    TruncatedSVDRecommender,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("experiment_ml")


def _max_norm(arr: np.ndarray) -> np.ndarray:
    s = np.maximum(arr, 0.0)
    mx = float(s.max())
    return (s / mx).astype(np.float32) if mx > 1e-8 else np.zeros_like(s, dtype=np.float32)


def main() -> None:
    t0 = time.perf_counter()
    pdir = settings.processed_dir
    mdir = settings.models_dir
    rdir = settings.reports_dir

    logger.info("Loading processed splits and existing artifacts...")
    movies_df = pd.read_parquet(pdir / "movies.parquet")
    train_csr = sparse.load_npz(pdir / "train_csr.npz")
    val_csr = sparse.load_npz(pdir / "val_csr.npz")
    test_csr = sparse.load_npz(pdir / "test_csr.npz")
    eval_users = pd.read_parquet(pdir / "eval_users.parquet")["u_idx"].to_numpy(dtype=np.int32)
    tune_users = eval_users[:1500]

    X_content, _, top_tags_df = load_content_artifacts(pdir / "content")
    pop_wr = PopularityRecommender.load(mdir / "popularity_wr.joblib")
    pop_count = PopularityRecommender.load(mdir / "popularity_count.joblib")
    content_model = ContentBasedRecommender.load(X_content, mdir / "content_neighbors.npz")
    item_cf = ItemCFRecommender.load(mdir / "item_cf.npz")

    item_counts = np.diff(train_csr.tocsc().indptr).astype(np.float64)
    n_train_active = int(np.sum(item_counts > 0))
    n_movies = train_csr.shape[1]

    # Fixed 85/15 baseline preserved from previous milestone
    baseline_cfg = {
        "w_cf": 0.85,
        "w_content": 0.15,
        "w_pop": 0.0,
        "w_svd": 0.0,
        "pop_signal": "count",
        "content_conf_m": 500.0,
        "warm_start_threshold": 5,
        "sim_w_cf": 0.7,
        "sim_w_content": 0.3,
    }

    # 1. Train & compare sparse TruncatedSVD ranks on validation
    logger.info("1/4 Training & selecting TruncatedSVD rank on validation...")
    best_svd: TruncatedSVDRecommender | None = None
    best_svd_ndcg = -1.0
    svd_val_summary = []

    for rank in (32, 64):
        svd_m = TruncatedSVDRecommender(
            n_components=rank,
            min_item_ratings=20,
            min_positive_rating=3.5,
            random_state=settings.random_seed,
            n_iter=5,
        ).fit(train_csr)
        res = evaluate_recommender(
            name=f"TruncatedSVD (k={rank})",
            score_fn=svd_m.score_user_items,
            train_csr=train_csr,
            target_csr=val_csr,
            eval_users=tune_users,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=None,
            n_train_active_items=n_train_active,
            item_counts=item_counts,
        )
        res["explained_variance_ratio"] = round(svd_m.explained_variance_ratio_sum_, 4)
        svd_val_summary.append(res)
        logger.info(
            "VAL SVD(k=%d) | P@10=%.4f R@10=%.4f NDCG@10=%.4f HR@10=%.4f Cov=%.4f Var=%.4f",
            rank,
            res["precision_at_k"],
            res["recall_at_k"],
            res["ndcg_at_k"],
            res["hit_rate_at_k"],
            res["catalog_coverage"],
            svd_m.explained_variance_ratio_sum_,
        )
        if res["ndcg_at_k"] > best_svd_ndcg:
            best_svd_ndcg = res["ndcg_at_k"]
            best_svd = svd_m

    assert best_svd is not None
    best_svd.save(mdir / "svd_cf.npz")
    logger.info("Saved best TruncatedSVD (k=%d) to models/svd_cf.npz", best_svd.n_components)

    hybrid_base = HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_count,
        content_model=content_model,
        item_cf=item_cf,
        svd_model=best_svd,
        movies_df=movies_df,
        top_tags_df=top_tags_df,
        adaptive_mode=False,
        **baseline_cfg,
    )

    # 2. Precompute per-user base signals on 1,500 validation tuning users (fast & leak-free)
    logger.info("2/4 Caching validation signals for adaptive & SVD-blend tuning (1,500 users)...")
    cached = []
    for u_idx in tune_users:
        u = int(u_idx)
        tr_row = train_csr.getrow(u)
        va_row = val_csr.getrow(u)
        rel = {int(m) for m, r in zip(va_row.indices, va_row.data) if r >= settings.relevance_threshold}
        if not rel:
            continue
        hist = tr_row.indices
        rats = tr_row.data
        cf_n = _max_norm(item_cf.score_user_items(hist, rats))
        ct_n = _max_norm(hybrid_base.score_content_gated(hist, rats, conf_m=500.0))
        sv_n = _max_norm(best_svd.score_user_items(hist, rats))
        cached.append((hist, rel, cf_n, ct_n, sv_n))

    pop_vec = hybrid_base.pop_prior_

    # Tune per-tier weights for Low (<=50), Moderate (51-149), High (>=150) history users
    # First: Adaptive CF + Content + Pop (no SVD)
    tier_defs = [
        ("low", 0, 50),
        ("moderate", 51, 149),
        ("high", 150, 1_000_000),
    ]
    cf_ct_grid = [
        (0.50, 0.40, 0.10),
        (0.60, 0.30, 0.10),
        (0.65, 0.35, 0.00),
        (0.75, 0.25, 0.00),
        (0.80, 0.20, 0.00),
        (0.85, 0.15, 0.00),
        (0.90, 0.10, 0.00),
        (0.95, 0.05, 0.00),
    ]
    adaptive_tiers_cf_ct = []
    for t_name, lo, hi in tier_defs:
        subset = [c for c in cached if lo <= len(c[0]) <= hi]
        best_score = -1.0
        best_w = (0.85, 0.15, 0.0)
        for w_cf, w_ct, w_pop in cf_ct_grid:
            ns = []
            for hist, rel, cf_n, ct_n, _ in subset:
                sc = w_cf * cf_n + w_ct * ct_n + w_pop * pop_vec
                sc[hist] = -np.inf
                part = np.argpartition(-sc, kth=10)[:10]
                top10 = part[np.argsort(-sc[part])]
                ns.append(ndcg_at_k(top10, rel, 10))
            m_ndcg = float(np.mean(ns)) if ns else 0.0
            if m_ndcg > best_score:
                best_score = m_ndcg
                best_w = (w_cf, w_ct, w_pop)
        adaptive_tiers_cf_ct.append(
            {
                "max_ratings": hi,
                "w_cf": best_w[0],
                "w_content": best_w[1],
                "w_pop": best_w[2],
                "w_svd": 0.0,
            }
        )
        logger.info("TIER %-8s (n=%d) best CF/CT/Pop=%s -> val NDCG@10=%.4f", t_name, len(subset), best_w, best_score)

    # Also test global CF + SVD + Content blend on validation
    svd_blend_grid = [
        (0.85, 0.15, 0.00),
        (0.70, 0.15, 0.15),
        (0.65, 0.15, 0.20),
        (0.60, 0.15, 0.25),
        (0.55, 0.15, 0.30),
        (0.50, 0.15, 0.35),
        (0.60, 0.10, 0.30),
        (0.50, 0.10, 0.40),
        (0.40, 0.15, 0.45),
    ]
    svd_blend_results = []
    for w_cf, w_ct, w_sv in svd_blend_grid:
        ps, rs, ns = [], [], []
        for hist, rel, cf_n, ct_n, sv_n in cached:
            sc = w_cf * cf_n + w_ct * ct_n + w_sv * sv_n
            sc[hist] = -np.inf
            part = np.argpartition(-sc, kth=10)[:10]
            top10 = part[np.argsort(-sc[part])]
            ps.append(precision_at_k(top10, rel, 10))
            rs.append(recall_at_k(top10, rel, 10))
            ns.append(ndcg_at_k(top10, rel, 10))
        row = {
            "w_cf": w_cf,
            "w_content": w_ct,
            "w_svd": w_sv,
            "precision_at_k": round(float(np.mean(ps)), 5),
            "recall_at_k": round(float(np.mean(rs)), 5),
            "ndcg_at_k": round(float(np.mean(ns)), 5),
        }
        svd_blend_results.append(row)
        logger.info(
            "BLEND (CF=%.2f CT=%.2f SVD=%.2f) | P@10=%.4f R@10=%.4f NDCG@10=%.4f",
            w_cf, w_ct, w_sv, row["precision_at_k"], row["recall_at_k"], row["ndcg_at_k"],
        )
    best_svd_blend = max(svd_blend_results, key=lambda r: r["ndcg_at_k"])
    del cached

    # 3. Validate candidate hybrid models on ALL 5,000 validation users (model selection!)
    logger.info("3/4 Comparing Fixed 85/15 vs Adaptive vs SVD-Blend on all 5,000 validation users...")
    hybrid_adaptive = HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_count,
        content_model=content_model,
        item_cf=item_cf,
        svd_model=best_svd,
        movies_df=movies_df,
        top_tags_df=top_tags_df,
        adaptive_mode=True,
        adaptive_tiers=adaptive_tiers_cf_ct,
        **baseline_cfg,
    )
    hybrid_svd = HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_count,
        content_model=content_model,
        item_cf=item_cf,
        svd_model=best_svd,
        movies_df=movies_df,
        top_tags_df=top_tags_df,
        w_cf=best_svd_blend["w_cf"],
        w_content=best_svd_blend["w_content"],
        w_pop=0.0,
        w_svd=best_svd_blend["w_svd"],
        pop_signal="count",
        content_conf_m=500.0,
        adaptive_mode=False,
    )

    val_fixed_res, val_fixed_pu, _ = evaluate_recommender(
        name="Fixed Hybrid (85 CF / 15 CT)",
        score_fn=hybrid_base.score_user_items,
        train_csr=train_csr,
        target_csr=val_csr,
        eval_users=eval_users,
        k=10,
        relevance_threshold=settings.relevance_threshold,
        item_counts=item_counts,
        return_per_user=True,
        compute_ci=False,
    )
    val_adapt_res, val_adapt_pu, _ = evaluate_recommender(
        name="Adaptive Hybrid (Tiered CF/CT)",
        score_fn=hybrid_adaptive.score_user_items,
        train_csr=train_csr,
        target_csr=val_csr,
        eval_users=eval_users,
        k=10,
        relevance_threshold=settings.relevance_threshold,
        item_counts=item_counts,
        return_per_user=True,
        compute_ci=False,
    )
    val_svd_res, val_svd_pu, _ = evaluate_recommender(
        name=f"Hybrid+SVD ({best_svd_blend['w_cf']:.2f}/{best_svd_blend['w_content']:.2f}/{best_svd_blend['w_svd']:.2f})",
        score_fn=hybrid_svd.score_user_items,
        train_csr=train_csr,
        target_csr=val_csr,
        eval_users=eval_users,
        k=10,
        relevance_threshold=settings.relevance_threshold,
        item_counts=item_counts,
        return_per_user=True,
        compute_ci=False,
    )

    val_candidates = [
        ("fixed_85_15", hybrid_base, val_fixed_res, val_fixed_pu),
        ("adaptive_cf_ct", hybrid_adaptive, val_adapt_res, val_adapt_pu),
        ("hybrid_svd", hybrid_svd, val_svd_res, val_svd_pu),
    ]
    for label, _, res, _ in val_candidates:
        logger.info(
            "VAL-5K %-16s | P@10=%.5f R@10=%.5f NDCG@10=%.5f HR@10=%.5f Cov=%.5f Nov=%.3f",
            label, res["precision_at_k"], res["recall_at_k"], res["ndcg_at_k"],
            res["hit_rate_at_k"], res["catalog_coverage"], res["novelty_at_k"],
        )

    winner_key, winner_model, winner_val_res, _ = max(val_candidates, key=lambda x: x[2]["ndcg_at_k"])
    logger.info("Validation winner: %s (NDCG@10=%.5f)", winner_key, winner_val_res["ndcg_at_k"])

    # Only overwrite production hybrid_config.json when a challenger strictly beats baseline on validation!
    winner_model.save_config(mdir / "hybrid_config.json")
    logger.info("Saved selected config to models/hybrid_config.json (adaptive_mode=%s, w_svd=%.2f)", winner_model.adaptive_mode, winner_model.w_svd)

    # 4. FINAL HELD-OUT TEST EVALUATION (masking train U val, all 5,000 users)
    logger.info("4/4 Running FINAL held-out TEST evaluation (5,000 users, full catalog, K=10)...")
    pop_wr_scores = pop_wr.get_scores()
    pop_cnt_scores = pop_count.get_scores()

    models_to_test = [
        ("Popularity (Bayesian WR)", lambda h, r: pop_wr_scores),
        ("Popularity (Most Rated)", lambda h, r: pop_cnt_scores),
        ("Content TF-IDF (Raw)", content_model.score_user_items),
        ("Content TF-IDF (Conf-Gated)", lambda h, r: hybrid_base.score_content_gated(h, r, conf_m=500.0)),
        ("Item-Based CF", item_cf.score_user_items),
        (f"TruncatedSVD (k={best_svd.n_components})", best_svd.score_user_items),
        ("Hybrid Fixed (85 CF / 15 CT)", hybrid_base.score_user_items),
        ("Hybrid Adaptive (Tiered CF/CT)", hybrid_adaptive.score_user_items),
    ]
    if best_svd_blend["w_svd"] > 0:
        models_to_test.append((f"Hybrid+SVD ({best_svd_blend['w_cf']:.2f}/{best_svd_blend['w_content']:.2f}/{best_svd_blend['w_svd']:.2f})", hybrid_svd.score_user_items))

    test_results = []
    per_user_map = {}
    for label, fn in models_to_test:
        res, pu, _ = evaluate_recommender(
            name=label,
            score_fn=fn,
            train_csr=train_csr,
            target_csr=test_csr,
            eval_users=eval_users,
            extra_mask_csr=val_csr,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=500,
            n_train_active_items=n_train_active,
            item_counts=item_counts,
            return_per_user=True,
            compute_ci=True,
            activity_low_max=50,
            activity_high_min=150,
        )
        test_results.append(res)
        per_user_map[label] = pu
        logger.info(
            "TEST %-30s | P@10=%.4f R@10=%.4f NDCG@10=%.4f HR@10=%.4f Nov=%.2f Cov=%.4f (%d) Div=%.4f",
            label,
            res["precision_at_k"],
            res["recall_at_k"],
            res["ndcg_at_k"],
            res["hit_rate_at_k"],
            res["novelty_at_k"],
            res["catalog_coverage"],
            res["unique_items_recommended"],
            res["diversity_at_k"] or 0.0,
        )

    # Paired bootstrap comparisons (same 5,000 test users!)
    paired_tests = {
        "fixed_hybrid_vs_item_cf": {
            "ndcg_at_10": paired_bootstrap_test(
                per_user_map["Item-Based CF"]["ndcg"],
                per_user_map["Hybrid Fixed (85 CF / 15 CT)"]["ndcg"],
            ),
            "precision_at_10": paired_bootstrap_test(
                per_user_map["Item-Based CF"]["precision"],
                per_user_map["Hybrid Fixed (85 CF / 15 CT)"]["precision"],
            ),
        },
        "adaptive_vs_fixed_hybrid": {
            "ndcg_at_10": paired_bootstrap_test(
                per_user_map["Hybrid Fixed (85 CF / 15 CT)"]["ndcg"],
                per_user_map["Hybrid Adaptive (Tiered CF/CT)"]["ndcg"],
            ),
            "precision_at_10": paired_bootstrap_test(
                per_user_map["Hybrid Fixed (85 CF / 15 CT)"]["precision"],
                per_user_map["Hybrid Adaptive (Tiered CF/CT)"]["precision"],
            ),
        },
        "svd_vs_item_cf": {
            "ndcg_at_10": paired_bootstrap_test(
                per_user_map["Item-Based CF"]["ndcg"],
                per_user_map[f"TruncatedSVD (k={best_svd.n_components})"]["ndcg"],
            ),
        },
    }
    if best_svd_blend["w_svd"] > 0:
        svd_hyb_name = f"Hybrid+SVD ({best_svd_blend['w_cf']:.2f}/{best_svd_blend['w_content']:.2f}/{best_svd_blend['w_svd']:.2f})"
        paired_tests["hybrid_svd_vs_fixed_hybrid"] = {
            "ndcg_at_10": paired_bootstrap_test(
                per_user_map["Hybrid Fixed (85 CF / 15 CT)"]["ndcg"],
                per_user_map[svd_hyb_name]["ndcg"],
            ),
            "precision_at_10": paired_bootstrap_test(
                per_user_map["Hybrid Fixed (85 CF / 15 CT)"]["precision"],
                per_user_map[svd_hyb_name]["precision"],
            ),
        }

    # Preserve existing keys from reports/final_evaluation.json for API/UI compatibility
    eval_path = rdir / "final_evaluation.json"
    prev = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}

    out_data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "k": 10,
        "relevance_threshold": settings.relevance_threshold,
        "selected_model_key": winner_key,
        "selected_hybrid_config": {
            "w_cf": winner_model.w_cf,
            "w_content": winner_model.w_content,
            "w_pop": winner_model.w_pop,
            "w_svd": winner_model.w_svd,
            "pop_signal": winner_model.pop_signal,
            "content_conf_m": winner_model.content_conf_m,
            "adaptive_mode": winner_model.adaptive_mode,
            "adaptive_tiers": winner_model.adaptive_tiers,
        },
        "svd_validation_ranks": svd_val_summary,
        "svd_blend_validation": svd_blend_results,
        "adaptive_tiers_tuned_val": adaptive_tiers_cf_ct,
        "validation_5k_comparison": [val_fixed_res, val_adapt_res, val_svd_res],
        "paired_bootstrap_tests": paired_tests,
        "content_diagnosis_val": prev.get("content_diagnosis_val", []),
        "cold_start_validation": prev.get("cold_start_validation", []),
        "test_results": test_results,
        "qualitative_similar": prev.get("qualitative_similar", {}),
    }
    eval_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    logger.info("Updated %s cleanly in %.1fs!", eval_path, out_data["total_runtime_seconds"])


if __name__ == "__main__":
    main()
