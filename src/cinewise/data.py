"""Data loading, schema validation, cleaning, temporal splitting, and CSR builders."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)

# Matches trailing "(1995)" or malformed double-paren "(1983))"
SINGLE_YEAR_RE = re.compile(r"\s*\((\d{4})\)+\s*$")
# Matches trailing year range "(1995-1996)" or en-dash
RANGE_YEAR_RE = re.compile(r"\s*\((\d{4})[–-]\d{4}\)\s*$")
# Keep any valid cinema year (oldest MovieLens entry is 1874)
MIN_VALID_YEAR = 1874
MAX_VALID_YEAR = 2025


def parse_title_and_year(raw_title: str) -> tuple[str, int | None]:
    """Extract clean movie title and release year from a MovieLens title string."""
    if not isinstance(raw_title, str):
        return "", None

    text = raw_title.strip()
    match = SINGLE_YEAR_RE.search(text)
    if match:
        year = int(match.group(1))
        if MIN_VALID_YEAR <= year <= MAX_VALID_YEAR:
            return text[: match.start()].strip(), year
        return text, None

    range_match = RANGE_YEAR_RE.search(text)
    if range_match:
        year = int(range_match.group(1))
        if MIN_VALID_YEAR <= year <= MAX_VALID_YEAR:
            return text[: range_match.start()].strip(), year

    return text, None


def parse_genres(raw_genres: str) -> list[str]:
    """Split pipe-separated MovieLens genres, returning [] for '(no genres listed)'."""
    if not isinstance(raw_genres, str):
        return []
    text = raw_genres.strip()
    if not text or text == "(no genres listed)":
        return []
    return [g.strip() for g in text.split("|") if g.strip() and g.strip() != "(no genres listed)"]


def normalize_tag(raw_tag: object) -> str:
    """Lowercase, strip, and collapse internal whitespace in a user-applied tag."""
    if not isinstance(raw_tag, str):
        return ""
    return " ".join(raw_tag.strip().lower().split())


def load_and_clean_movies(raw_dir: Path) -> pd.DataFrame:
    """Load movies.csv and links.csv, validate IDs, parse year & genres, assign m_idx."""
    movies = pd.read_csv(
        raw_dir / "movies.csv",
        dtype={"movieId": "int32", "title": "str", "genres": "str"},
    )
    links = pd.read_csv(
        raw_dir / "links.csv",
        dtype={"movieId": "int32", "imdbId": "str", "tmdbId": "str"},
    )

    if movies["movieId"].isna().any() or movies["movieId"].duplicated().any():
        raise ValueError("movies.csv contains null or duplicate movieId values")
    if set(movies["movieId"]) != set(links["movieId"]):
        logger.warning("movies.csv and links.csv movieId sets differ; using left join.")

    df = movies.merge(links[["movieId", "imdbId", "tmdbId"]], on="movieId", how="left")
    df = df.sort_values("movieId").reset_index(drop=True)
    df["m_idx"] = np.arange(len(df), dtype=np.int32)

    parsed = df["title"].map(parse_title_and_year)
    df["title_clean"] = [p[0] for p in parsed]
    df["year"] = pd.array([p[1] for p in parsed], dtype="Int16")
    df["decade"] = (df["year"] // 10 * 10).astype("Int16")

    genre_lists = df["genres"].map(parse_genres)
    df["genres_list"] = genre_lists
    df["genres_clean"] = genre_lists.map(lambda gs: "|".join(gs) if gs else "")
    df["n_genres"] = genre_lists.map(len).astype(np.int8)

    # Preserve leading zeros on imdbId; normalize missing strings to None/NA
    df["imdbId"] = df["imdbId"].where(df["imdbId"].notna(), pd.NA)
    df["tmdbId"] = df["tmdbId"].where(df["tmdbId"].notna(), pd.NA)

    return df[
        [
            "m_idx",
            "movieId",
            "title",
            "title_clean",
            "year",
            "decade",
            "genres_clean",
            "n_genres",
            "imdbId",
            "tmdbId",
        ]
    ]


def load_and_clean_tags(
    raw_dir: Path,
    valid_movie_ids: set[int],
    chunk_size: int = 500_000,
) -> pd.DataFrame:
    """Chunk-load tags.csv, normalize & drop empties, deduplicate (user, movie, tag)."""
    frames: list[pd.DataFrame] = []
    raw_rows = 0
    dropped_empty = 0

    for chunk in pd.read_csv(
        raw_dir / "tags.csv",
        dtype={"userId": "int32", "movieId": "int32", "tag": "str", "timestamp": "int64"},
        chunksize=chunk_size,
    ):
        raw_rows += len(chunk)
        chunk = chunk[chunk["movieId"].isin(valid_movie_ids)].copy()
        chunk["tag_norm"] = chunk["tag"].map(normalize_tag)
        mask = chunk["tag_norm"] != ""
        dropped_empty += int((~mask).sum())
        chunk = chunk.loc[mask, ["userId", "movieId", "tag_norm", "timestamp"]]
        frames.append(chunk)

    tags = pd.concat(frames, ignore_index=True)
    tags = tags.sort_values("timestamp").drop_duplicates(
        subset=["userId", "movieId", "tag_norm"], keep="first"
    )
    tags = tags.reset_index(drop=True)
    logger.info(
        "Cleaned tags: %d raw -> %d deduplicated (%d null/empty dropped)",
        raw_rows,
        len(tags),
        dropped_empty,
    )
    return tags


def load_ratings_arrays(
    raw_dir: Path,
    movie_id_to_idx: dict[int, int],
    chunk_size: int = 2_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream ratings.csv into compact typed NumPy arrays (no pandas full-table copy).

    Returns:
        u_idx (int32), m_idx (int32), ratings (float32), timestamps (int64), unique_user_ids (int32)
    """
    # Map movieId -> m_idx using a vectorized lookup table (max MovieLens movieId < 300k)
    max_mid = max(movie_id_to_idx.keys())
    lookup = np.full(max_mid + 1, -1, dtype=np.int32)
    for mid, idx in movie_id_to_idx.items():
        lookup[mid] = idx

    u_chunks: list[np.ndarray] = []
    m_chunks: list[np.ndarray] = []
    r_chunks: list[np.ndarray] = []
    t_chunks: list[np.ndarray] = []

    for chunk in pd.read_csv(
        raw_dir / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
        chunksize=chunk_size,
    ):
        if chunk.isna().any().any():
            raise ValueError("ratings.csv contains unexpected null values")
        m_raw = chunk["movieId"].to_numpy(copy=False)
        if m_raw.max() > max_mid or np.any(lookup[m_raw] < 0):
            raise ValueError("ratings.csv contains movieId absent from movies.csv")

        r_raw = chunk["rating"].to_numpy(copy=False)
        if np.any((r_raw < 0.5) | (r_raw > 5.0)):
            raise ValueError("ratings.csv contains rating outside [0.5, 5.0]")

        u_chunks.append(chunk["userId"].to_numpy(copy=True))
        m_chunks.append(lookup[m_raw].copy())
        r_chunks.append(r_raw.copy())
        t_chunks.append(chunk["timestamp"].to_numpy(copy=True))

    user_ids = np.concatenate(u_chunks)
    m_idx = np.concatenate(m_chunks)
    ratings = np.concatenate(r_chunks)
    timestamps = np.concatenate(t_chunks)
    del u_chunks, m_chunks, r_chunks, t_chunks

    # Check if user_ids are already non-decreasing (guaranteed by MovieLens README)
    if np.any(np.diff(user_ids) < 0):
        logger.info("Sorting ratings by userId before contiguous mapping...")
        order = np.argsort(user_ids, kind="mergesort")
        user_ids = user_ids[order]
        m_idx = m_idx[order]
        ratings = ratings[order]
        timestamps = timestamps[order]

    # Fast run-length encoding for contiguous sorted user_ids -> u_idx in 0..n_users-1
    change_pts = np.flatnonzero(np.diff(user_ids) != 0) + 1
    starts = np.concatenate(([0], change_pts))
    unique_user_ids = user_ids[starts].copy()
    counts = np.diff(np.concatenate((starts, [len(user_ids)])))
    u_idx = np.repeat(np.arange(len(unique_user_ids), dtype=np.int32), counts)
    del user_ids

    logger.info(
        "Loaded %d ratings across %d users into compact arrays (~%.1f MB)",
        len(u_idx),
        len(unique_user_ids),
        (u_idx.nbytes + m_idx.nbytes + ratings.nbytes + timestamps.nbytes) / 1024**2,
    )
    return u_idx, m_idx, ratings, timestamps, unique_user_ids


def temporal_user_split(
    u_idx: np.ndarray,
    m_idx: np.ndarray,
    timestamps: np.ndarray,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> np.ndarray:
    """Assign each interaction to train (0), val (1), or test (2) chronologically per user.

    Requires `u_idx` to be sorted/contiguous (as returned by `load_ratings_arrays`).
    Uses deterministic (timestamp, m_idx) ordering within each user.
    """
    n = len(u_idx)
    if n == 0:
        return np.empty(0, dtype=np.int8)

    if np.any(np.diff(u_idx) < 0):
        raise ValueError("u_idx must be non-decreasing for contiguous per-user splitting")

    split = np.zeros(n, dtype=np.int8)
    boundaries = np.concatenate(([0], np.flatnonzero(np.diff(u_idx) != 0) + 1, [n]))

    for i in range(len(boundaries) - 1):
        start = int(boundaries[i])
        end = int(boundaries[i + 1])
        count = end - start
        if count < 3:
            # Keep all interactions in train if a user ever has <3 ratings
            continue

        # Stable chronological sort with m_idx tie-break
        local_ts = timestamps[start:end]
        local_m = m_idx[start:end]
        order = np.lexsort((local_m, local_ts))

        n_test = max(1, int(round(count * test_ratio)))
        n_val = max(1, int(round(count * val_ratio)))
        if n_test + n_val >= count:
            n_test = 1
            n_val = 1
        n_train = count - n_val - n_test

        split[start + order[n_train : n_train + n_val]] = 1
        split[start + order[n_train + n_val :]] = 2

    return split


def build_csr_matrix(
    u_idx: np.ndarray,
    m_idx: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_movies: int,
) -> sparse.csr_matrix:
    """Build a float32 CSR user-item rating matrix with canonical shape."""
    mat = sparse.csr_matrix(
        (ratings.astype(np.float32, copy=False), (u_idx, m_idx)),
        shape=(n_users, n_movies),
        dtype=np.float32,
    )
    mat.sum_duplicates()
    mat.sort_indices()
    return mat


def filter_tags_no_leakage(
    tags_df: pd.DataFrame,
    val_u_idx: np.ndarray,
    val_m_idx: np.ndarray,
    test_u_idx: np.ndarray,
    test_m_idx: np.ndarray,
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
) -> tuple[pd.DataFrame, int]:
    """Remove tag applications tied to (user, movie) pairs held out in val or test.

    Prevents a user's tag on a held-out movie from leaking into that movie's
    content representation during offline evaluation.
    """
    n_movies = len(movie_ids)
    # Encode (user_id, movie_id) as sorted int64 keys for fast vectorized membership check
    held_u = np.concatenate((val_u_idx, test_u_idx))
    held_m = np.concatenate((val_m_idx, test_m_idx))
    held_keys = np.sort(
        user_ids[held_u].astype(np.int64) * (int(movie_ids.max()) + 1)
        + movie_ids[held_m].astype(np.int64)
    )

    tag_keys = (
        tags_df["userId"].to_numpy(dtype=np.int64) * (int(movie_ids.max()) + 1)
        + tags_df["movieId"].to_numpy(dtype=np.int64)
    )
    pos = np.searchsorted(held_keys, tag_keys)
    in_held = (pos < len(held_keys)) & (held_keys[np.minimum(pos, len(held_keys) - 1)] == tag_keys)
    removed = int(in_held.sum())
    filtered = tags_df.loc[~in_held].reset_index(drop=True)
    logger.info(
        "Tag leakage filter: removed %d / %d tags on val/test (user, movie) pairs (catalog=%d)",
        removed,
        len(tags_df),
        n_movies,
    )
    return filtered, removed


def select_eval_users(
    val_csr: sparse.csr_matrix,
    test_csr: sparse.csr_matrix,
    n_users_sample: int,
    relevance_threshold: float,
    seed: int,
) -> np.ndarray:
    """Deterministically sample users with >=1 relevant item in both val and test."""
    val_pos = (val_csr >= relevance_threshold).sum(axis=1).A1 > 0
    test_pos = (test_csr >= relevance_threshold).sum(axis=1).A1 > 0
    eligible = np.flatnonzero(val_pos & test_pos).astype(np.int32)
    rng = np.random.default_rng(seed)
    sample_size = min(n_users_sample, len(eligible))
    chosen = np.sort(rng.choice(eligible, size=sample_size, replace=False)).astype(np.int32)
    logger.info(
        "Selected %d eval users (out of %d eligible with >=1 rating >= %.1f in val & test)",
        len(chosen),
        len(eligible),
        relevance_threshold,
    )
    return chosen
