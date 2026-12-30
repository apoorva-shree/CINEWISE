"""Unit tests for base recommenders and ranking evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse

from cinewise.evaluation import ndcg_at_k, precision_at_k, recall_at_k
from cinewise.recommenders import ContentBasedRecommender, ItemCFRecommender, PopularityRecommender


def test_popularity_bayesian_prevents_single_vote_bias() -> None:
    # Movie 0: 1 rating of 5.0 (raw mean = 5.0)
    # Movie 1: 100 ratings of 4.5
    # Movie 2: 100 ratings of 3.0
    # Movie 3: 0 ratings (cold-start)
    rows, cols, vals = [], [], []
    # User 0 rates movie 0 = 5.0
    rows.append(0)
    cols.append(0)
    vals.append(5.0)
    for u in range(100):
        rows.extend([u, u])
        cols.extend([1, 2])
        vals.extend([4.5, 3.0])

    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(100, 4), dtype=np.float32)
    pop = PopularityRecommender(m=25.0, strategy="weighted_rating").fit(mat)
    top_ids, _ = pop.recommend_top_k(k=4)

    assert int(top_ids[0]) == 1  # 100 votes @ 4.5 beats 1 vote @ 5.0
    assert int(top_ids[-1]) == 3  # unrated cold-start item ranks last


def test_content_recommender_similarity_profile_and_explain() -> None:
    # 3 sci-fi-like docs, 1 comedy doc
    X = sparse.csr_matrix(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.9, 0.1, 0.0],
            [0.9, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    model = ContentBasedRecommender(top_k_neighbors=2).fit(X, precompute_neighbors=True)
    sim_ids, sim_vals = model.get_similar(0, k=2)
    assert set(sim_ids.tolist()) == {1, 2}
    assert np.all(sim_vals > 0.9)

    rec_ids, _ = model.recommend_for_history(
        item_indices=np.array([0], dtype=np.int32),
        ratings=np.array([5.0], dtype=np.float32),
        k=2,
        exclude_indices=np.array([0], dtype=np.int32),
    )
    assert 3 not in rec_ids.tolist()

    exp = model.explain_overlap("Sci-Fi|Action", "Sci-Fi|Thriller", "space|dystopia|ai", "space|ai|robot")
    assert exp["shared_genres"] == ["Sci-Fi"]
    assert exp["shared_tags"] == ["ai", "space"]


def test_item_cf_cooccurrence_and_seed_explanation() -> None:
    # Construct 6 users where items (0, 1) are strongly co-liked and item (2) is separate
    rows = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    cols = [0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2]
    vals = [5.0, 5.0, 4.5, 4.5, 4.0, 4.5, 5.0, 4.0, 5.0, 5.0, 5.0]
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(6, 4), dtype=np.float32)

    cf = ItemCFRecommender(top_k=3, min_item_ratings=2, shrinkage=1.0).fit(mat)
    sim_ids, sim_vals = cf.get_similar(0, k=2)
    assert int(sim_ids[0]) == 1
    assert float(sim_vals[0]) > 0.5

    # User who liked item 0 should get item 1 recommended with item 0 as seed explanation
    recs, _ = cf.recommend_for_history(
        item_indices=np.array([0], dtype=np.int32),
        ratings=np.array([5.0], dtype=np.float32),
        k=2,
        exclude_indices=np.array([0], dtype=np.int32),
    )
    assert int(recs[0]) == 1
    seeds = cf.find_top_seed_movies(
        item_indices=np.array([0], dtype=np.int32),
        ratings=np.array([5.0], dtype=np.float32),
        target_m_idx=1,
    )
    assert seeds and seeds[0][0] == 0


def test_ranking_metrics_exact_values() -> None:
    recommended = np.array([10, 20, 30, 40])
    relevant = {20, 40, 50}
    assert math.isclose(precision_at_k(recommended, relevant, 4), 2 / 4)
    assert math.isclose(recall_at_k(recommended, relevant, 4), 2 / 3)
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(5)
    expected_idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(recommended, relevant, 4), expected_dcg / expected_idcg)
    assert ndcg_at_k(recommended, set(), 4) == 0.0
