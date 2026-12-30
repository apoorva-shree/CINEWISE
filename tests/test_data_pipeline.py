"""Unit and artifact integrity tests for Milestone 2 data preprocessing."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cinewise.config import settings
from cinewise.data import normalize_tag, parse_genres, parse_title_and_year, temporal_user_split


def test_parse_title_and_year_variants() -> None:
    assert parse_title_and_year("Toy Story (1995)") == ("Toy Story", 1995)
    assert parse_title_and_year("Some Movie (1983))") == ("Some Movie", 1983)
    assert parse_title_and_year("Mini Series (1999-2001)") == ("Mini Series", 1999)
    assert parse_title_and_year("Millions Game, The (Das Millionenspiel)") == (
        "Millions Game, The (Das Millionenspiel)",
        None,
    )
    assert parse_title_and_year("Future Film (2099)") == ("Future Film (2099)", None)


def test_parse_genres_variants() -> None:
    assert parse_genres("Adventure|Animation|Comedy") == ["Adventure", "Animation", "Comedy"]
    assert parse_genres("(no genres listed)") == []
    assert parse_genres("") == []


def test_normalize_tag() -> None:
    assert normalize_tag("  Sci-Fi   Classic  ") == "sci-fi classic"
    assert normalize_tag(None) == ""
    assert normalize_tag("   ") == ""


def test_temporal_user_split_monotonic_and_complete() -> None:
    # Two users: user 0 has 10 ratings, user 1 has 5 ratings (out of timestamp order)
    u_idx = np.array([0] * 10 + [1] * 5, dtype=np.int32)
    m_idx = np.arange(15, dtype=np.int32)
    timestamps = np.array(
        [100, 30, 20, 80, 10, 60, 40, 70, 50, 90, 5, 1, 4, 2, 3],
        dtype=np.int64,
    )
    split = temporal_user_split(u_idx, m_idx, timestamps, val_ratio=0.1, test_ratio=0.1)

    for u in (0, 1):
        mask = u_idx == u
        tr_ts = timestamps[mask & (split == 0)]
        va_ts = timestamps[mask & (split == 1)]
        te_ts = timestamps[mask & (split == 2)]
        assert len(tr_ts) >= 1 and len(va_ts) >= 1 and len(te_ts) >= 1
        assert tr_ts.max() <= va_ts.min()
        assert va_ts.max() <= te_ts.min()


PROCESSED_READY = (settings.processed_dir / "dataset_summary.json").exists()


@pytest.mark.skipif(not PROCESSED_READY, reason="Run scripts/build_dataset.py first")
class TestProcessedArtifacts:
    def test_summary_and_split_integrity(self) -> None:
        summary = json.loads((settings.processed_dir / "dataset_summary.json").read_text())
        assert summary["n_total_ratings"] == 32_000_204
        assert summary["n_catalog_movies"] == 87_585
        assert summary["movies"]["with_parsed_year"] > 86_000
        assert summary["splits"]["train_val_monotonic"] is True
        assert summary["splits"]["val_test_monotonic"] is True
        assert (
            summary["splits"]["train_rows"]
            + summary["splits"]["val_rows"]
            + summary["splits"]["test_rows"]
            == 32_000_204
        )

    def test_movies_and_csr_shapes_aligned(self) -> None:
        movies = pd.read_parquet(settings.processed_dir / "movies.parquet")
        assert len(movies) == 87_585
        assert movies["m_idx"].is_monotonic_increasing
        assert int(movies["m_idx"].min()) == 0
        assert int(movies["m_idx"].max()) == 87_584
        # Leading zero preservation on imdbId
        toy_story = movies.loc[movies["movieId"] == 1].iloc[0]
        assert toy_story["imdbId"] == "0114709"
        assert int(toy_story["year"]) == 1995

        summary = json.loads((settings.processed_dir / "dataset_summary.json").read_text())
        n_u, n_m = summary["n_users"], summary["n_catalog_movies"]
        train_csr = sparse.load_npz(settings.processed_dir / "train_csr.npz")
        val_csr = sparse.load_npz(settings.processed_dir / "val_csr.npz")
        test_csr = sparse.load_npz(settings.processed_dir / "test_csr.npz")

        assert train_csr.shape == (n_u, n_m)
        assert val_csr.shape == (n_u, n_m)
        assert test_csr.shape == (n_u, n_m)
        assert train_csr.nnz == summary["splits"]["train_rows"]
        assert val_csr.nnz == summary["splits"]["val_rows"]
        assert test_csr.nnz == summary["splits"]["test_rows"]

        # Zero pairwise interaction overlap across splits
        assert train_csr.multiply(val_csr).nnz == 0
        assert train_csr.multiply(test_csr).nnz == 0
        assert val_csr.multiply(test_csr).nnz == 0

    def test_content_tfidf_aligned_and_normalized(self) -> None:
        X = sparse.load_npz(settings.processed_dir / "content" / "content_tfidf.npz")
        assert X.shape[0] == 87_585
        norms = np.sqrt(X.multiply(X).sum(axis=1).A1)
        nonzero = norms > 0
        assert np.allclose(norms[nonzero], 1.0, atol=1e-4)
        # ~99% of movies have non-empty content vectors (~1% lack genres, common tags, and common title terms)
        assert nonzero.mean() >= 0.985
