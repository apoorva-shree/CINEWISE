"""Feature engineering for content-based movie representations (TF-IDF)."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


def _genre_doc(genres_clean: str) -> str:
    """Convert pipe-separated genres to whitespace tokens safe for TF-IDF."""
    if not genres_clean:
        return ""
    tokens = []
    for g in genres_clean.split("|"):
        tok = g.strip().lower().replace("-", "").replace(" ", "_")
        if tok:
            tokens.append(tok)
    return " ".join(tokens)


def build_movie_tag_docs(
    n_movies: int,
    tags_df: pd.DataFrame,
    movie_id_to_idx: dict[int, int],
    max_tags_per_movie: int = 80,
) -> tuple[list[str], pd.DataFrame]:
    """Aggregate normalized tags per movie (top tags by frequency) for TF-IDF.

    Returns:
        tag_docs: list of length `n_movies` aligned to `m_idx`
        top_tags_df: DataFrame with columns [m_idx, top_tags] (pipe-separated human-readable tags)
    """
    counts = (
        tags_df.groupby(["movieId", "tag_norm"], sort=False)
        .size()
        .reset_index(name="freq")
    )
    counts = counts.sort_values(["movieId", "freq", "tag_norm"], ascending=[True, False, True])
    counts = counts.groupby("movieId", sort=False).head(max_tags_per_movie)

    tag_docs = [""] * n_movies
    top_tags = [""] * n_movies

    for mid, group in counts.groupby("movieId", sort=False):
        idx = movie_id_to_idx.get(int(mid))
        if idx is None:
            continue
        tags_list = group["tag_norm"].tolist()
        freqs = group["freq"].tolist()
        # Keep top human-readable tags for UI display & explanations
        top_tags[idx] = "|".join(tags_list[:15])
        # Cap repetition weight at log1p(freq) rounded (1..4) so mega-tagged hits don't skew cosine norms
        weighted_tokens = []
        for t, f in zip(tags_list, freqs):
            rep = min(4, max(1, int(round(np.log1p(f)))))
            tok = t.replace(" ", "_")
            weighted_tokens.extend([tok] * rep)
        tag_docs[idx] = " ".join(weighted_tokens)

    top_tags_df = pd.DataFrame(
        {"m_idx": np.arange(n_movies, dtype=np.int32), "top_tags": top_tags}
    )
    return tag_docs, top_tags_df


def build_content_feature_matrix(
    movies_df: pd.DataFrame,
    tag_docs: list[str],
    min_tag_df: int = 5,
    max_tag_features: int = 20_000,
    max_title_features: int = 10_000,
    genre_weight: float = 0.45,
    tag_weight: float = 0.45,
    title_weight: float = 0.10,
) -> tuple[sparse.csr_matrix, dict]:
    """Build L2-normalized weighted TF-IDF matrix combining genres, tags, and titles.

    Using separate vectorizers stacked with `scipy.sparse.hstack` gives explicit,
    interpretable control over modality weights and prevents movies with hundreds of
    tags from washing out genre signals.
    """
    genre_docs = movies_df["genres_clean"].map(_genre_doc).tolist()
    title_docs = movies_df["title_clean"].fillna("").str.lower().tolist()

    genre_vec = TfidfVectorizer(token_pattern=r"[a-z0-9_]+", lowercase=False)
    tag_vec = TfidfVectorizer(
        token_pattern=r"[^\s]+",
        lowercase=False,
        min_df=min_tag_df,
        max_features=max_tag_features,
        sublinear_tf=True,
    )
    title_vec = TfidfVectorizer(
        stop_words="english",
        min_df=2,
        max_features=max_title_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    X_genre = normalize(genre_vec.fit_transform(genre_docs), norm="l2", axis=1)
    X_tag = normalize(tag_vec.fit_transform(tag_docs), norm="l2", axis=1)
    X_title = normalize(title_vec.fit_transform(title_docs), norm="l2", axis=1)

    X_combined = sparse.hstack(
        [X_genre * genre_weight, X_tag * tag_weight, X_title * title_weight],
        format="csr",
        dtype=np.float32,
    )
    X_combined = normalize(X_combined, norm="l2", axis=1).astype(np.float32)

    artifacts = {
        "genre_vectorizer": genre_vec,
        "tag_vectorizer": tag_vec,
        "title_vectorizer": title_vec,
        "weights": {
            "genre": genre_weight,
            "tag": tag_weight,
            "title": title_weight,
        },
        "dims": {
            "genre": int(X_genre.shape[1]),
            "tag": int(X_tag.shape[1]),
            "title": int(X_title.shape[1]),
            "combined": int(X_combined.shape[1]),
        },
    }
    logger.info(
        "Built content TF-IDF matrix: shape=%s, nnz=%d (genre=%d, tag=%d, title=%d)",
        X_combined.shape,
        X_combined.nnz,
        artifacts["dims"]["genre"],
        artifacts["dims"]["tag"],
        artifacts["dims"]["title"],
    )
    return X_combined, artifacts


def save_content_artifacts(
    out_dir: Path,
    X_content: sparse.csr_matrix,
    artifacts: dict,
    top_tags_df: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_dir / "content_tfidf.npz", X_content)
    joblib.dump(artifacts, out_dir / "content_vectorizers.joblib")
    top_tags_df.to_parquet(out_dir / "movie_top_tags.parquet", index=False)


def load_content_artifacts(out_dir: Path) -> tuple[sparse.csr_matrix, dict, pd.DataFrame]:
    X_content = sparse.load_npz(out_dir / "content_tfidf.npz")
    artifacts = joblib.load(out_dir / "content_vectorizers.joblib")
    top_tags_df = pd.read_parquet(out_dir / "movie_top_tags.parquet")
    return X_content, artifacts, top_tags_df
