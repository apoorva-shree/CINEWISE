"""Train and evaluate base recommenders (Popularity, Content TF-IDF, Item-CF).

Fits strictly on the train split (`train_csr.npz` + train-filtered TF-IDF features),
evaluates all models on the exact same 5,000 validation users using full-catalog
ranking, prints qualitative sanity checks, and saves artifacts under `models/`.

Usage:
    .venv\\Scripts\\python.exe scripts/train_models.py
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
from cinewise.evaluation import evaluate_recommender
from cinewise.features import load_content_artifacts
from cinewise.recommenders import ContentBasedRecommender, ItemCFRecommender, PopularityRecommender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_models")


def main() -> None:
    t0 = time.perf_counter()
    pdir = settings.processed_dir
    mdir = settings.models_dir
    rdir = settings.reports_dir
    mdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processed datasets...")
    movies_df = pd.read_parquet(pdir / "movies.parquet")
    train_csr = sparse.load_npz(pdir / "train_csr.npz")
    val_csr = sparse.load_npz(pdir / "val_csr.npz")
    eval_users = pd.read_parquet(pdir / "eval_users.parquet")["u_idx"].to_numpy(dtype=np.int32)
    X_content, _, top_tags_df = load_content_artifacts(pdir / "content")
    n_train_active = int(np.sum(np.diff(train_csr.tocsc().indptr) > 0))

    titles = movies_df["title"].tolist()

    # 1. Popularity baselines (Milestone 3)
    logger.info("1/3 Fitting Popularity baselines...")
    pop_wr = PopularityRecommender(m=1000.0, strategy="weighted_rating").fit(train_csr)
    pop_wr.save(mdir / "popularity_wr.joblib")

    pop_cnt = PopularityRecommender(strategy="count").fit(train_csr)
    pop_cnt.save(mdir / "popularity_count.joblib")

    # Quick sanity: print top 5 by Bayesian WR vs count
    top_wr_idx, top_wr_sc = pop_wr.recommend_top_k(5)
    logger.info("Top 5 Bayesian WR (m=1000): %s", [(titles[i], round(float(s), 3)) for i, s in zip(top_wr_idx, top_wr_sc)])
    top_cnt_idx, _ = pop_cnt.recommend_top_k(5)
    logger.info("Top 5 Most Popular (count): %s", [titles[i] for i in top_cnt_idx])

    # 2. Content-Based TF-IDF (Milestone 4)
    logger.info("2/3 Building Content-Based top-50 neighbor index...")
    t_c = time.perf_counter()
    content_model = ContentBasedRecommender(top_k_neighbors=50, min_positive_rating=3.5, batch_size=512)
    content_model.fit(X_content, precompute_neighbors=True)
    content_model.save_neighbors(mdir)
    logger.info("Content model ready & saved in %.1fs", time.perf_counter() - t_c)

    # 3. Item-Based CF (Milestone 5)
    logger.info("3/3 Fitting Sparse Item-Based CF (min_item_ratings=20, top_k=50, shrinkage=25)...")
    t_cf = time.perf_counter()
    item_cf = ItemCFRecommender(
        top_k=50,
        min_item_ratings=20,
        min_positive_rating=3.5,
        shrinkage=25.0,
        batch_size=256,
    ).fit(train_csr)
    item_cf.save(mdir / "item_cf.npz")
    logger.info("ItemCF model ready & saved in %.1fs", time.perf_counter() - t_cf)

    # Qualitative sanity check on classic movies
    qual_checks = {}
    for mid in [1, 2571, 296]:  # Toy Story, The Matrix, Pulp Fiction
        row = movies_df.loc[movies_df["movieId"] == mid]
        if row.empty:
            continue
        idx = int(row.iloc[0]["m_idx"])
        c_ids, c_sims = content_model.get_similar(idx, k=5)
        cf_ids, cf_sims = item_cf.get_similar(idx, k=5)
        qual_checks[titles[idx]] = {
            "content_top5": [(titles[i], round(float(s), 3)) for i, s in zip(c_ids, c_sims)],
            "item_cf_top5": [(titles[i], round(float(s), 3)) for i, s in zip(cf_ids, cf_sims)],
        }
        logger.info("Similar to %s | Content: %s", titles[idx], [titles[i] for i in c_ids])
        logger.info("Similar to %s | Item-CF: %s", titles[idx], [titles[i] for i in cf_ids])

    # Evaluate all base models on the SAME 5,000 validation users (full catalog, K=10)
    logger.info("Evaluating base models on %d validation users (full catalog, K=10)...", len(eval_users))
    val_results = []
    pop_wr_scores = pop_wr.get_scores()
    pop_cnt_scores = pop_cnt.get_scores()

    for label, fn in [
        ("Popularity (Weighted Rating, m=1000)", lambda h, r: pop_wr_scores),
        ("Popularity (Most Rated Count)", lambda h, r: pop_cnt_scores),
        ("Content-Based (TF-IDF Profile)", content_model.score_user_items),
        ("Item-Based CF (Shrunk Cosine)", item_cf.score_user_items),
    ]:
        res = evaluate_recommender(
            name=label,
            score_fn=fn,
            train_csr=train_csr,
            target_csr=val_csr,
            eval_users=eval_users,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=500,
            n_train_active_items=n_train_active,
        )
        val_results.append(res)
        logger.info(
            "VAL %-38s | P@10=%.4f R@10=%.4f NDCG@10=%.4f Cov=%.4f Div=%.4f (%.1fs)",
            label,
            res["precision_at_k"],
            res["recall_at_k"],
            res["ndcg_at_k"],
            res["catalog_coverage"],
            res["diversity_at_k"] or 0.0,
            res["eval_seconds"],
        )

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "split": "validation",
        "k": 10,
        "relevance_threshold": settings.relevance_threshold,
        "n_train_active_items": n_train_active,
        "results": val_results,
        "qualitative_checks": qual_checks,
    }
    (rdir / "eval_base_models_val.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    logger.info("Saved validation results to %s (total %.1fs)", rdir / "eval_base_models_val.json", output["total_runtime_seconds"])


if __name__ == "__main__":
    main()
