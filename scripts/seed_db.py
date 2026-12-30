"""Seed the database `movies` table with the 87,585-movie catalog + offline popularity stats.

Idempotent: skips seeding if all catalog movies are already present unless `--force` is passed.

Usage:
    .venv\\Scripts\\python.exe scripts/seed_db.py
    DATABASE_URL=sqlite:///./data/cinewise_dev.db .venv\\Scripts\\python.exe scripts/seed_db.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import func, insert, select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cinewise.config import settings
from cinewise.db import Movie, SessionLocal, engine, init_db
from cinewise.recommenders import PopularityRecommender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("seed_db")


def seed_movies(force: bool = False, batch_size: int = 5000) -> int:
    init_db(engine)
    with SessionLocal() as db:
        existing_count = int(db.execute(select(func.count(Movie.movie_id))).scalar_one())
        if existing_count >= 87_585 and not force:
            logger.info("Database already contains %d movies. Skipping seed (use --force to refresh).", existing_count)
            return existing_count

    t0 = time.perf_counter()
    movies_df = pd.read_parquet(settings.processed_dir / "movies.parquet").sort_values("m_idx").reset_index(drop=True)
    tags_df = pd.read_parquet(settings.processed_dir / "content" / "movie_top_tags.parquet").sort_values("m_idx").reset_index(drop=True)
    pop_wr = PopularityRecommender.load(settings.models_dir / "popularity_wr.joblib")

    counts = pop_wr.item_counts_
    means = pop_wr.item_means_
    wr_scores = pop_wr.scores_
    assert counts is not None and means is not None and wr_scores is not None

    records = []
    for i, row in enumerate(movies_df.itertuples(index=False)):
        year_val = None if pd.isna(row.year) else int(row.year)
        imdb_val = None if pd.isna(row.imdbId) else str(row.imdbId)
        tmdb_val = None if pd.isna(row.tmdbId) else str(row.tmdbId)
        records.append(
            {
                "movie_id": int(row.movieId),
                "m_idx": int(row.m_idx),
                "title": str(row.title)[:512],
                "title_clean": str(row.title_clean)[:512],
                "year": year_val,
                "genres": str(row.genres_clean or ""),
                "top_tags": str(tags_df.iloc[i]["top_tags"] or ""),
                "imdb_id": imdb_val,
                "tmdb_id": tmdb_val,
                "rating_count": int(counts[i]),
                "mean_rating": float(means[i]),
                "weighted_rating": float(wr_scores[i]),
            }
        )

    with SessionLocal() as db:
        existing_ids = set(db.execute(select(Movie.movie_id)).scalars().all())
        if force and existing_ids:
            logger.info("Refreshing existing %d movie rows...", len(existing_ids))
            to_insert = [r for r in records if r["movie_id"] not in existing_ids]
            # Update stats in bulk only if needed; simplest safe refresh skips re-creating FKs
            for start in range(0, len(records), batch_size):
                batch = records[start : start + batch_size]
                if existing_ids:
                    for r in batch:
                        if r["movie_id"] in existing_ids:
                            db.merge(Movie(**r))
                db.commit()
        else:
            to_insert = [r for r in records if r["movie_id"] not in existing_ids]
            for start in range(0, len(to_insert), batch_size):
                db.execute(insert(Movie), to_insert[start : start + batch_size])
                db.commit()
                if (start + batch_size) % 20000 == 0 or start + batch_size >= len(to_insert):
                    logger.info("Inserted %d / %d movies", min(start + batch_size, len(to_insert)), len(to_insert))

        final_count = int(db.execute(select(func.count(Movie.movie_id))).scalar_one())

    logger.info("Seed complete: %d total movies in %.2fs.", final_count, time.perf_counter() - t0)
    return final_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed CINEWISE movie catalog into database.")
    parser.add_argument("--force", action="store_true", help="Refresh metadata for existing movies.")
    args = parser.parse_args()
    seed_movies(force=args.force)


if __name__ == "__main__":
    main()
