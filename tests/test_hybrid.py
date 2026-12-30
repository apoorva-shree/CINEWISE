"""Unit tests for HybridRecommender, cold-start routing, and explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from cinewise.recommenders import (
    ContentBasedRecommender,
    HybridRecommender,
    ItemCFRecommender,
    PopularityRecommender,
)


def _make_tiny_hybrid() -> HybridRecommender:
    # 5 movies: 0,1 = sci-fi favorites; 2,3 = drama favorites; 4 = cold-start unrated sci-fi
    movies = pd.DataFrame(
        {
            "m_idx": np.arange(5, dtype=np.int32),
            "movieId": [10, 20, 30, 40, 50],
            "title": ["Nova (2000)", "Orbit (2001)", "Tears (1998)", "Hope (1999)", "Comet (2023)"],
            "genres_clean": ["Sci-Fi|Action", "Sci-Fi|Action", "Drama", "Drama", "Sci-Fi|Action"],
        }
    )
    tags = pd.DataFrame(
        {
            "m_idx": np.arange(5, dtype=np.int32),
            "top_tags": ["space|future", "space|robot", "family|sad", "family|life", "space|future"],
        }
    )
    # 10 users rating movies 0..3; movie 4 has 0 ratings
    rows, cols, vals = [], [], []
    for u in range(5):
        rows.extend([u, u])
        cols.extend([0, 1])
        vals.extend([5.0, 4.5])
    for u in range(5, 10):
        rows.extend([u, u])
        cols.extend([2, 3])
        vals.extend([5.0, 4.0])
    train = sparse.csr_matrix((vals, (rows, cols)), shape=(10, 5), dtype=np.float32)

    X_content = sparse.csr_matrix(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.8, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.9, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    pop_wr = PopularityRecommender(m=2.0, strategy="weighted_rating").fit(train)
    pop_cnt = PopularityRecommender(strategy="count").fit(train)
    content = ContentBasedRecommender(top_k_neighbors=3).fit(X_content, precompute_neighbors=True)
    cf = ItemCFRecommender(top_k=3, min_item_ratings=2, shrinkage=1.0).fit(train)

    return HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_cnt,
        content_model=content,
        item_cf=cf,
        movies_df=movies,
        top_tags_df=tags,
        w_cf=0.7,
        w_content=0.15,
        w_pop=0.15,
        content_conf_m=2.0,
        warm_start_threshold=3,
    )


def test_cold_start_user_and_genre_onboarding() -> None:
    hybrid = _make_tiny_hybrid()
    recs = hybrid.recommend_for_user(
        item_indices=np.empty(0, dtype=np.int32),
        ratings=np.empty(0, dtype=np.float32),
        k=3,
        preferred_genres=["Drama"],
    )
    assert len(recs) == 3
    assert recs[0]["explanation"]["strategy"] == "cold_start_genre"
    assert recs[0]["movieId"] in {30, 40}


def test_personalized_recommendation_and_dislike_suppression() -> None:
    hybrid = _make_tiny_hybrid()
    recs = hybrid.recommend_for_user(
        item_indices=np.array([0], dtype=np.int32),
        ratings=np.array([5.0], dtype=np.float32),
        k=3,
    )
    assert recs[0]["movieId"] == 20  # Orbit pairs with Nova
    assert "Nova (2000)" in recs[0]["explanation"]["reason"]

    # Disliking movie 1 (m_idx=1) must exclude it immediately without retraining
    recs_after = hybrid.recommend_for_user(
        item_indices=np.array([0], dtype=np.int32),
        ratings=np.array([5.0], dtype=np.float32),
        disliked_indices=np.array([1], dtype=np.int32),
        k=3,
    )
    assert all(r["m_idx"] != 1 for r in recs_after)


def test_cold_item_similar_movie_fallback() -> None:
    hybrid = _make_tiny_hybrid()
    # Movie 4 (Comet) has 0 ratings -> must fall back to content_cold_item cleanly
    sims = hybrid.recommend_similar_movies(m_idx=4, k=2)
    assert len(sims) == 2
    assert sims[0]["explanation"]["strategy"] == "content_cold_item"
    assert sims[0]["movieId"] in {10, 20}
