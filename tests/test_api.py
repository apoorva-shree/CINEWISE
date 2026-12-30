"""End-to-end integration tests for FastAPI, DB, JWT auth, and live personalization."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backend.main import create_app
from cinewise.config import settings
from cinewise.db import Base, Movie, get_db
from cinewise.recommenders import HybridRecommender, PopularityRecommender


@pytest.fixture(scope="module")
def client():
    """Spin up FastAPI with an isolated in-memory SQLite DB & REAL MovieLens ML models."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    # Load real trained hybrid recommender once for the test module
    recommender = HybridRecommender.load_from_artifacts(
        processed_dir=settings.processed_dir,
        models_dir=settings.models_dir,
    )
    pop_wr = PopularityRecommender.load(settings.models_dir / "popularity_wr.joblib")
    movies_df = pd.read_parquet(settings.processed_dir / "movies.parquet").sort_values("m_idx").reset_index(drop=True)
    tags_df = pd.read_parquet(settings.processed_dir / "content" / "movie_top_tags.parquet").sort_values("m_idx").reset_index(drop=True)

    # Seed a representative subset of movies: top-500 popular + classics + 1 cold-start unrated movie
    counts = pop_wr.item_counts_
    means = pop_wr.item_means_
    wr = pop_wr.scores_
    assert counts is not None and means is not None and wr is not None

    top_idx = set(int(i) for i in pop_wr.ranked_indices_[:300])  # type: ignore[index]
    classic_ids = {1, 2, 296, 318, 356, 2571, 2959}  # Toy Story, Jumanji, Pulp Fiction, Shawshank, Forrest Gump, Matrix, Fight Club
    for m in movies_df.loc[movies_df["movieId"].isin(classic_ids), "m_idx"].tolist():
        top_idx.add(int(m))
    # Include a real cold-start movie with 0 train ratings
    cold_rows = movies_df.loc[(counts == 0) & (movies_df["n_genres"] > 0)]
    cold_movie_id = int(cold_rows.iloc[0]["movieId"])
    top_idx.add(int(cold_rows.iloc[0]["m_idx"]))

    # Also include top-10 neighbors of The Matrix (2571) so personalized recs resolve in DB
    matrix_idx = int(movies_df.loc[movies_df["movieId"] == 2571, "m_idx"].iloc[0])
    for n_rec in recommender.recommend_similar_movies(matrix_idx, k=20):
        top_idx.add(int(n_rec["m_idx"]))

    # And ensure top recommendations for Matrix-only history are present in the test DB
    import numpy as np
    for n_rec in recommender.recommend_for_user(
        np.array([matrix_idx], dtype=np.int32),
        np.array([5.0], dtype=np.float32),
        k=25,
    ):
        top_idx.add(int(n_rec["m_idx"]))

    with TestingSession() as db:
        objs = []
        for idx in sorted(top_idx):
            row = movies_df.iloc[idx]
            objs.append(
                Movie(
                    movie_id=int(row["movieId"]),
                    m_idx=int(row["m_idx"]),
                    title=str(row["title"]),
                    title_clean=str(row["title_clean"]),
                    year=None if pd.isna(row["year"]) else int(row["year"]),
                    genres=str(row["genres_clean"] or ""),
                    top_tags=str(tags_df.iloc[idx]["top_tags"] or ""),
                    imdb_id=None if pd.isna(row["imdbId"]) else str(row["imdbId"]),
                    tmdb_id=None if pd.isna(row["tmdbId"]) else str(row["tmdbId"]),
                    rating_count=int(counts[idx]),
                    mean_rating=float(means[idx]),
                    weighted_rating=float(wr[idx]),
                )
            )
        db.add_all(objs)
        db.commit()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app = create_app(recommender=recommender, init_database=False)
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        tc.cold_movie_id = cold_movie_id  # type: ignore[attr-defined]
        yield tc


def test_health_and_model_metrics(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["recommender_loaded"] is True
    assert body["catalog_size"] == 87_585

    m = client.get("/api/v1/analytics/model-metrics")
    assert m.status_code == 200
    assert len(m.json()["test_results"]) == 6


def test_movies_search_filter_and_cold_item_similar(client: TestClient) -> None:
    r = client.get("/api/v1/movies", params={"q": "Matrix", "page_size": 5})
    assert r.status_code == 200
    data = r.json()
    assert data["total"] >= 1
    assert any("Matrix" in item["title"] for item in data["items"])

    # Unknown movie -> 404
    assert client.get("/api/v1/movies/99999999").status_code == 404

    # Real movie details + hybrid similar movies
    d = client.get("/api/v1/movies/2571")
    assert d.status_code == 200
    assert "Sci-Fi" in d.json()["genres"]

    sims = client.get("/api/v1/movies/2571/similar", params={"k": 5})
    assert sims.status_code == 200
    assert len(sims.json()) >= 3
    assert sims.json()[0]["explanation"]["strategy"] == "hybrid_similar"


def test_full_auth_rating_feedback_watchlist_personalization_flow(client: TestClient) -> None:
    # Unauthenticated protected route -> 401
    assert client.get("/api/v1/recommendations/personalized").status_code == 401

    # Register
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "username": "neo_tester",
            "email": "neo@cinewise.test",
            "password": "securepassword123",
            "preferred_genres": ["Sci-Fi"],
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Duplicate register -> 409
    dup = client.post(
        "/api/v1/auth/register",
        json={"username": "neo_tester", "email": "neo@cinewise.test", "password": "securepassword123"},
    )
    assert dup.status_code == 409

    # Wrong password login -> 401
    bad_login = client.post("/api/v1/auth/login", json={"username": "neo_tester", "password": "wrong"})
    assert bad_login.status_code == 401

    # Valid login -> 200
    ok_login = client.post("/api/v1/auth/login", json={"username": "neo_tester", "password": "securepassword123"})
    assert ok_login.status_code == 200

    # Cold-start personalized recs (0 ratings + Sci-Fi preference)
    cold = client.get("/api/v1/recommendations/personalized", headers=headers, params={"k": 10})
    assert cold.status_code == 200
    assert cold.json()["strategy"] == "cold_start_genre"
    assert cold.json()["total_ratings_used"] == 0

    # Rate The Matrix (2571) = 5.0 -> updates recommendations immediately without retraining!
    rate = client.post("/api/v1/ratings", headers=headers, json={"movie_id": 2571, "rating": 5.0})
    assert rate.status_code == 201
    assert rate.json()["rating"] == 5.0

    # Invalid rating step -> 422
    bad_rate = client.post("/api/v1/ratings", headers=headers, json={"movie_id": 2571, "rating": 4.3})
    assert bad_rate.status_code == 422

    warm = client.get("/api/v1/recommendations/personalized", headers=headers, params={"k": 10})
    assert warm.status_code == 200
    warm_body = warm.json()
    assert warm_body["strategy"] == "warm_start_hybrid"
    assert warm_body["total_ratings_used"] == 1
    rec_ids = [item["movie"]["movie_id"] for item in warm_body["items"]]
    assert 2571 not in rec_ids  # rated movie excluded

    # Dislike top recommendation -> must immediately vanish on next call
    top_rec_id = rec_ids[0]
    fb = client.post(
        "/api/v1/recommendations/feedback",
        headers=headers,
        json={"movie_id": top_rec_id, "action": "dislike"},
    )
    assert fb.status_code == 201

    after = client.get("/api/v1/recommendations/personalized", headers=headers, params={"k": 10})
    after_ids = [item["movie"]["movie_id"] for item in after.json()["items"]]
    assert top_rec_id not in after_ids

    # Watchlist add / list / remove
    assert client.post("/api/v1/watchlist/296", headers=headers).status_code == 201
    wl = client.get("/api/v1/watchlist", headers=headers).json()
    assert len(wl) == 1 and wl[0]["movie"]["movie_id"] == 296
    assert client.delete("/api/v1/watchlist/296", headers=headers).status_code == 204

    # History & real analytics
    hist = client.get("/api/v1/history", headers=headers).json()
    assert len(hist) >= 3  # rate + dislike + watchlist_add + watchlist_remove

    an = client.get("/api/v1/analytics/me", headers=headers).json()
    assert an["stage"] == "warm_start"
    assert an["total_ratings"] == 1
    assert an["dislikes_count"] == 1
    assert "Sci-Fi" in an["genre_distribution"]
