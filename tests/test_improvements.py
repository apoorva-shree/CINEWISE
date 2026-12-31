"""Tests for TruncatedSVD, adaptive hybrid weighting, extended metrics, onboarding, and watched status."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy import sparse
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backend.main import create_app
from cinewise.config import settings
from cinewise.db import Base, Movie, get_db, init_db
from cinewise.evaluation import (
    bootstrap_ci,
    breakdown_by_activity,
    hit_rate_at_k,
    novelty_at_k,
    paired_bootstrap_test,
)
from cinewise.recommenders import (
    ContentBasedRecommender,
    HybridRecommender,
    ItemCFRecommender,
    PopularityRecommender,
    TruncatedSVDRecommender,
)


def _tiny_matrix_and_meta():
    movies = pd.DataFrame(
        {
            "m_idx": np.arange(6, dtype=np.int32),
            "movieId": [10, 20, 30, 40, 50, 60],
            "title": ["Nova (2000)", "Orbit (2001)", "Star (2002)", "Tears (1998)", "Hope (1999)", "Comet (2023)"],
            "genres_clean": ["Sci-Fi|Action", "Sci-Fi|Action", "Sci-Fi", "Drama", "Drama", "Sci-Fi|Action"],
        }
    )
    tags = pd.DataFrame(
        {
            "m_idx": np.arange(6, dtype=np.int32),
            "top_tags": ["space|ai", "space|robot", "future|ai", "family|sad", "family|life", "space|ai"],
        }
    )
    rows, cols, vals = [], [], []
    # Users 0..4 like sci-fi (0,1,2)
    for u in range(5):
        rows.extend([u, u, u])
        cols.extend([0, 1, 2])
        vals.extend([5.0, 4.5, 4.0])
    # Users 5..9 like drama (3,4)
    for u in range(5, 10):
        rows.extend([u, u])
        cols.extend([3, 4])
        vals.extend([5.0, 4.5])
    # Movie 5 has 0 ratings (cold-start item)
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(10, 6), dtype=np.float32)
    X_content = sparse.csr_matrix(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.8, 0.0, 0.0],
            [0.9, 0.6, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.9, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    return mat, X_content, movies, tags


def test_truncated_svd_sparse_fit_foldin_and_save(tmp_path: Path) -> None:
    mat, _, _, _ = _tiny_matrix_and_meta()
    svd = TruncatedSVDRecommender(n_components=3, min_item_ratings=2, random_state=42).fit(mat)
    assert svd.item_factors_ is not None
    assert svd.item_factors_.shape == (6, 3)

    # User liking sci-fi movie 0 should score sci-fi movies (1,2) above drama (3,4)
    scores = svd.score_user_items(np.array([0], dtype=np.int32), np.array([5.0], dtype=np.float32))
    assert float(scores[1]) > float(scores[3])
    assert float(scores[5]) == 0.0  # cold item stays 0

    out_path = tmp_path / "svd_test.npz"
    svd.save(out_path)
    loaded = TruncatedSVDRecommender.load(out_path)
    scores_loaded = loaded.score_user_items(np.array([0], dtype=np.int32), np.array([5.0], dtype=np.float32))
    assert np.allclose(scores, scores_loaded, atol=1e-2)


def test_adaptive_hybrid_weight_tiers_and_explanations() -> None:
    mat, X_content, movies, tags = _tiny_matrix_and_meta()
    pop_wr = PopularityRecommender(m=2.0, strategy="weighted_rating").fit(mat)
    pop_cnt = PopularityRecommender(strategy="count").fit(mat)
    content = ContentBasedRecommender(top_k_neighbors=3).fit(X_content, precompute_neighbors=True)
    cf = ItemCFRecommender(top_k=3, min_item_ratings=2, shrinkage=1.0).fit(mat)
    svd = TruncatedSVDRecommender(n_components=3, min_item_ratings=2, random_state=42).fit(mat)

    tiers = [
        {"max_ratings": 10, "w_cf": 0.55, "w_content": 0.35, "w_pop": 0.10, "w_svd": 0.0},
        {"max_ratings": 30, "w_cf": 0.75, "w_content": 0.25, "w_pop": 0.0, "w_svd": 0.0},
        {"max_ratings": 1000, "w_cf": 0.90, "w_content": 0.10, "w_pop": 0.0, "w_svd": 0.0},
    ]
    hybrid = HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_cnt,
        content_model=content,
        item_cf=cf,
        svd_model=svd,
        movies_df=movies,
        top_tags_df=tags,
        w_cf=0.85,
        w_content=0.15,
        w_pop=0.0,
        content_conf_m=2.0,
        warm_start_threshold=3,
        adaptive_mode=True,
        adaptive_tiers=tiers,
    )

    assert hybrid.resolve_weights(1) == (0.25, 0.35, 0.40, 0.0)
    assert hybrid.resolve_weights(5) == (0.55, 0.35, 0.10, 0.0)
    assert hybrid.resolve_weights(20) == (0.75, 0.25, 0.0, 0.0)
    assert hybrid.resolve_weights(100) == (0.90, 0.10, 0.0, 0.0)

    # 5-item history triggers adaptive_hybrid strategy + grounded seed explanation
    recs = hybrid.recommend_for_user(
        item_indices=np.array([0, 2, 0, 1, 2], dtype=np.int32),  # length=5 -> tier 1
        ratings=np.array([5.0, 4.5, 5.0, 4.0, 4.5], dtype=np.float32),
        k=2,
        exclude_indices=np.array([0, 2], dtype=np.int32),
    )
    assert recs and recs[0]["explanation"]["strategy"] == "adaptive_hybrid"
    assert "reason" in recs[0]["explanation"] and len(recs[0]["explanation"]["reason"]) > 10


def test_extended_evaluation_metrics_and_bootstrap() -> None:
    rec = np.array([0, 1, 2, 3])
    assert hit_rate_at_k(rec, {2}, 4) == 1.0
    assert hit_rate_at_k(rec, {99}, 4) == 0.0

    probs = np.array([0.5, 0.25, 0.125, 0.5])
    # -log2(0.5)=1, -log2(0.25)=2, -log2(0.125)=3 -> mean = 2.0
    assert math.isclose(novelty_at_k(rec, probs, 3), 2.0)

    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    paired = paired_bootstrap_test([0.1, 0.1, 0.1, 0.1, 0.1], [0.5, 0.5, 0.5, 0.5, 0.5], n_boot=500, seed=42)
    assert math.isclose(paired["mean_diff"], 0.4)
    assert paired["win_rate_b"] == 1.0
    assert paired["p_value"] < 0.05

    pu = {
        "precision": np.array([0.1, 0.2, 0.3]),
        "recall": np.array([0.1, 0.2, 0.3]),
        "ndcg": np.array([0.1, 0.2, 0.3]),
        "hit_rate": np.array([1.0, 1.0, 1.0]),
        "novelty": np.array([8.0, 9.0, 10.0]),
        "history_len": np.array([30, 80, 200], dtype=np.int32),
    }
    tiers = breakdown_by_activity(pu, low_max=50, high_min=150)
    assert tiers["low (<=50)"]["n_users"] == 1
    assert tiers["moderate (51-149)"]["n_users"] == 1
    assert tiers["high (>=150)"]["n_users"] == 1


def test_onboarding_and_watchlist_watched_api() -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    init_db(engine)

    mat, X_content, movies, tags = _tiny_matrix_and_meta()
    pop_wr = PopularityRecommender(m=2.0, strategy="weighted_rating").fit(mat)
    pop_cnt = PopularityRecommender(strategy="count").fit(mat)
    content = ContentBasedRecommender(top_k_neighbors=3).fit(X_content, precompute_neighbors=True)
    cf = ItemCFRecommender(top_k=3, min_item_ratings=2, shrinkage=1.0).fit(mat)
    hybrid = HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_cnt,
        content_model=content,
        item_cf=cf,
        movies_df=movies,
        top_tags_df=tags,
        content_conf_m=2.0,
        warm_start_threshold=3,
    )

    with TestingSession() as db:
        for row in movies.itertuples(index=False):
            db.add(
                Movie(
                    movie_id=int(row.movieId),
                    m_idx=int(row.m_idx),
                    title=str(row.title),
                    title_clean=str(row.title).split(" (")[0],
                    year=2000,
                    genres=str(row.genres_clean),
                    top_tags="",
                    rating_count=10,
                    mean_rating=4.0,
                    weighted_rating=3.9,
                )
            )
        db.commit()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app = create_app(recommender=hybrid, init_database=False)
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as tc:
        reg = tc.post(
            "/api/v1/auth/register",
            json={"username": "onboarder", "email": "ob@cinewise.test", "password": "password123"},
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # Onboarding with 2 liked sci-fi movies (10, 20) immediately personalizes recs & sets genre prefs
        ob = tc.post("/api/v1/recommendations/onboarding", headers=headers, json={"movie_ids": [10, 20], "k": 4})
        assert ob.status_code == 201
        body = ob.json()
        assert body["total_ratings_used"] == 2
        assert body["strategy"] == "warm_start_hybrid"
        rec_ids = [item["movie"]["movie_id"] for item in body["items"]]
        assert 10 not in rec_ids and 20 not in rec_ids
        assert 30 in rec_ids  # Star (Sci-Fi) recommended

        # Watchlist watched status toggle + filtering
        assert tc.post("/api/v1/watchlist/40", headers=headers).status_code == 201
        wl_all = tc.get("/api/v1/watchlist", headers=headers).json()
        assert len(wl_all) == 1 and wl_all[0]["watched"] is False

        pat = tc.patch("/api/v1/watchlist/40", headers=headers, json={"watched": True})
        assert pat.status_code == 200
        assert pat.json()["watched"] is True
        assert pat.json()["watched_at"] is not None

        assert len(tc.get("/api/v1/watchlist", headers=headers, params={"watched": True}).json()) == 1
        assert len(tc.get("/api/v1/watchlist", headers=headers, params={"watched": False}).json()) == 0
        assert tc.get("/api/v1/auth/me", headers=headers).json()["preferred_genres"]  # seeded from onboarding

        # Rate 10 = 5.0 then dislike 10 -> 10 must NOT stay as positive seed!
        assert tc.post("/api/v1/ratings", headers=headers, json={"movie_id": 10, "rating": 5.0}).status_code == 201
        assert tc.post("/api/v1/recommendations/feedback", headers=headers, json={"movie_id": 10, "action": "dislike"}).status_code == 201
        after = tc.get("/api/v1/recommendations/personalized", headers=headers, params={"k": 4}).json()
        assert all(item["movie"]["movie_id"] != 10 for item in after["items"])
