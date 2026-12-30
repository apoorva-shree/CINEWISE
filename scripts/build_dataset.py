"""Reproducible Milestone 2 data preprocessing & feature engineering pipeline.

Reads raw MovieLens 32M CSVs from data/raw/ml-32m/, validates & cleans schemas,
performs a deterministic per-user chronological train/val/test split, filters
held-out tag leakage, builds sparse CSR rating matrices and L2-normalized
TF-IDF content features, and writes compact typed artifacts to data/processed/.

Usage:
    .venv\\Scripts\\python.exe scripts/build_dataset.py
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
from cinewise.data import (
    build_csr_matrix,
    filter_tags_no_leakage,
    load_and_clean_movies,
    load_and_clean_tags,
    load_ratings_arrays,
    select_eval_users,
    temporal_user_split,
)
from cinewise.features import (
    build_content_feature_matrix,
    build_movie_tag_docs,
    save_content_artifacts,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_dataset")


def main() -> None:
    t0 = time.perf_counter()
    out_dir = settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("1/6 Loading and cleaning movies + links...")
    movies_df = load_and_clean_movies(settings.raw_data_dir)
    n_movies = len(movies_df)
    movie_ids = movies_df["movieId"].to_numpy(dtype=np.int32)
    movie_id_to_idx = {int(mid): int(idx) for idx, mid in enumerate(movie_ids)}
    movies_df.to_parquet(out_dir / "movies.parquet", index=False)
    logger.info("Saved movies.parquet (%d movies)", n_movies)

    logger.info("2/6 Streaming ratings.csv into compact typed arrays...")
    u_idx, m_idx, ratings, timestamps, unique_user_ids = load_ratings_arrays(
        settings.raw_data_dir,
        movie_id_to_idx=movie_id_to_idx,
        chunk_size=settings.chunk_size,
    )
    n_users = len(unique_user_ids)
    n_ratings = len(u_idx)
    pd.DataFrame(
        {"u_idx": np.arange(n_users, dtype=np.int32), "userId": unique_user_ids}
    ).to_parquet(out_dir / "user_map.parquet", index=False)
    movies_df[["m_idx", "movieId"]].to_parquet(out_dir / "movie_map.parquet", index=False)

    logger.info(
        "3/6 Running per-user chronological split (val=%.2f, test=%.2f)...",
        settings.val_ratio,
        settings.test_ratio,
    )
    split = temporal_user_split(
        u_idx=u_idx,
        m_idx=m_idx,
        timestamps=timestamps,
        val_ratio=settings.val_ratio,
        test_ratio=settings.test_ratio,
    )

    train_mask = split == 0
    val_mask = split == 1
    test_mask = split == 2

    train_u, train_m, train_r, train_t = (
        u_idx[train_mask], m_idx[train_mask], ratings[train_mask], timestamps[train_mask]
    )
    val_u, val_m, val_r, val_t = (
        u_idx[val_mask], m_idx[val_mask], ratings[val_mask], timestamps[val_mask]
    )
    test_u, test_m, test_r, test_t = (
        u_idx[test_mask], m_idx[test_mask], ratings[test_mask], timestamps[test_mask]
    )
    del u_idx, m_idx, ratings, timestamps, split, train_mask, val_mask, test_mask

    # Save Parquet splits
    for name, (su, sm, sr, st) in [
        ("train", (train_u, train_m, train_r, train_t)),
        ("val", (val_u, val_m, val_r, val_t)),
        ("test", (test_u, test_m, test_r, test_t)),
    ]:
        pd.DataFrame(
            {"u_idx": su, "m_idx": sm, "rating": sr, "timestamp": st}
        ).to_parquet(out_dir / f"{name}_ratings.parquet", index=False)
        logger.info("Saved %s_ratings.parquet (%d rows)", name, len(su))

    # Build & save CSR matrices
    train_csr = build_csr_matrix(train_u, train_m, train_r, n_users, n_movies)
    val_csr = build_csr_matrix(val_u, val_m, val_r, n_users, n_movies)
    test_csr = build_csr_matrix(test_u, test_m, test_r, n_users, n_movies)
    sparse.save_npz(out_dir / "train_csr.npz", train_csr)
    sparse.save_npz(out_dir / "val_csr.npz", val_csr)
    sparse.save_npz(out_dir / "test_csr.npz", test_csr)

    # Check item cold-start rate in val/test
    train_item_counts = np.diff(train_csr.tocsc().indptr)
    val_unseen_items = int(np.sum(train_item_counts[val_m] == 0))
    test_unseen_items = int(np.sum(train_item_counts[test_m] == 0))

    # Sample deterministic evaluation users
    eval_users = select_eval_users(
        val_csr=val_csr,
        test_csr=test_csr,
        n_users_sample=settings.eval_num_users,
        relevance_threshold=settings.relevance_threshold,
        seed=settings.random_seed,
    )
    pd.DataFrame({"u_idx": eval_users}).to_parquet(out_dir / "eval_users.parquet", index=False)

    # Quick per-user monotonicity sanity check (vectorized across all users)
    max_train_ts = np.full(n_users, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(max_train_ts, train_u, train_t)
    min_val_ts = np.full(n_users, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(min_val_ts, val_u, val_t)
    max_val_ts = np.full(n_users, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(max_val_ts, val_u, val_t)
    min_test_ts = np.full(n_users, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(min_test_ts, test_u, test_t)
    mono_train_val = bool(np.all(max_train_ts <= min_val_ts))
    mono_val_test = bool(np.all(max_val_ts <= min_test_ts))

    del train_u, train_m, train_r, train_t, train_csr, val_csr, test_csr

    logger.info("4/6 Cleaning tags and filtering held-out (user, movie) tag leakage...")
    tags_clean = load_and_clean_tags(settings.raw_data_dir, set(movie_id_to_idx.keys()))
    tags_train, removed_leak_tags = filter_tags_no_leakage(
        tags_clean,
        val_u_idx=val_u,
        val_m_idx=val_m,
        test_u_idx=test_u,
        test_m_idx=test_m,
        user_ids=unique_user_ids,
        movie_ids=movie_ids,
    )
    tags_train.to_parquet(out_dir / "tags_clean.parquet", index=False)

    logger.info("5/6 Building TF-IDF content features (genres + train-filtered tags + titles)...")
    tag_docs, top_tags_df = build_movie_tag_docs(
        n_movies=n_movies,
        tags_df=tags_train,
        movie_id_to_idx=movie_id_to_idx,
    )
    X_content, content_artifacts = build_content_feature_matrix(
        movies_df=movies_df,
        tag_docs=tag_docs,
        min_tag_df=settings.min_tag_df,
        max_tag_features=settings.max_tag_features,
        max_title_features=settings.max_title_features,
        genre_weight=settings.genre_weight,
        tag_weight=settings.tag_weight,
        title_weight=settings.title_weight,
    )
    save_content_artifacts(out_dir / "content", X_content, content_artifacts, top_tags_df)

    logger.info("6/6 Writing dataset_summary.json...")
    runtime = round(time.perf_counter() - t0, 2)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": runtime,
        "random_seed": settings.random_seed,
        "n_users": n_users,
        "n_catalog_movies": n_movies,
        "n_total_ratings": n_ratings,
        "splits": {
            "train_rows": int(n_ratings - len(val_u) - len(test_u)),
            "val_rows": int(len(val_u)),
            "test_rows": int(len(test_u)),
            "val_ratio_actual": round(len(val_u) / n_ratings, 4),
            "test_ratio_actual": round(len(test_u) / n_ratings, 4),
            "train_val_monotonic": mono_train_val,
            "val_test_monotonic": mono_val_test,
            "val_interactions_on_unseen_items": val_unseen_items,
            "test_interactions_on_unseen_items": test_unseen_items,
            "eval_users_count": int(len(eval_users)),
            "relevance_threshold": settings.relevance_threshold,
        },
        "movies": {
            "with_parsed_year": int(movies_df["year"].notna().sum()),
            "missing_year": int(movies_df["year"].isna().sum()),
            "with_genres": int((movies_df["n_genres"] > 0).sum()),
            "without_genres": int((movies_df["n_genres"] == 0).sum()),
            "missing_tmdb_id": int(movies_df["tmdbId"].isna().sum()),
            "movies_with_train_ratings": int(np.sum(train_item_counts > 0)),
            "movies_without_train_ratings": int(np.sum(train_item_counts == 0)),
        },
        "tags": {
            "deduplicated_tags": int(len(tags_clean)),
            "removed_val_test_leakage_tags": removed_leak_tags,
            "retained_tags": int(len(tags_train)),
            "movies_with_any_tag": int((top_tags_df["top_tags"] != "").sum()),
        },
        "content_tfidf": {
            "shape": [int(X_content.shape[0]), int(X_content.shape[1])],
            "nnz": int(X_content.nnz),
            "dims": content_artifacts["dims"],
            "weights": content_artifacts["weights"],
            "min_tag_df": settings.min_tag_df,
        },
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Pipeline finished cleanly in %.2fs.", runtime)


if __name__ == "__main__":
    main()
