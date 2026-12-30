"""Memory-efficient Exploratory Data Analysis for MovieLens 32M.

Reads the raw CSV files from data/raw/ml-32m/ using chunked streaming reads
for large tables (ratings.csv, tags.csv), computes exact dataset diagnostics,
saves structured statistics to reports/eda_summary.json, generates plots in
reports/figures/, and writes reports/eda_report.md.

Usage:
    python scripts/run_eda.py
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "ml-32m"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dark cinematic palette matching the planned app theme
BG_COLOR = "#0F1117"
PANEL_COLOR = "#1A1D26"
TEXT_COLOR = "#EAECEF"
MUTED_COLOR = "#9AA4B2"
ACCENT = "#E50914"
ACCENT_ALT = "#3B82F6"
ACCENT_GOLD = "#F59E0B"
GRID_COLOR = "#2A2F3A"

YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
YEAR_RANGE_RE = re.compile(r"\(\d{4}[–-]\d{4}\)\s*$")


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": PANEL_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "xtick.color": MUTED_COLOR,
            "ytick.color": MUTED_COLOR,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.6,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "savefig.facecolor": BG_COLOR,
            "savefig.edgecolor": BG_COLOR,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def pct_dict(values: np.ndarray) -> dict[str, float]:
    qs = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    pcts = np.percentile(values, qs)
    return {f"p{q}": float(round(v, 3)) for q, v in zip(qs, pcts)}


def analyze_movies() -> tuple[dict, pd.DataFrame]:
    movies = pd.read_csv(RAW_DIR / "movies.csv", dtype={"movieId": "int32", "title": "str", "genres": "str"})
    n_movies = len(movies)
    n_unique_ids = int(movies["movieId"].nunique())
    n_dup_titles = int(movies["title"].duplicated().sum())

    # Extract release year
    extracted_year = movies["title"].str.extract(YEAR_RE)[0]
    years = pd.to_numeric(extracted_year, errors="coerce")
    has_year = years.notna()
    range_titles = int(movies["title"].str.contains(YEAR_RANGE_RE, na=False).sum())
    sample_no_year = movies.loc[~has_year, "title"].head(10).tolist()
    min_year = int(years.min()) if has_year.any() else None
    max_year = int(years.max()) if has_year.any() else None
    anomalous_old = movies.loc[years < 1888, "title"].head(10).tolist()
    anomalous_new = movies.loc[years > 2023, "title"].head(10).tolist()

    # Genres
    genre_lists = movies["genres"].str.split("|")
    genre_counts = Counter()
    pair_counts = Counter()
    n_genres_per_movie = []
    no_genre_count = 0

    for g_list in genre_lists:
        if g_list == ["(no genres listed)"]:
            no_genre_count += 1
            n_genres_per_movie.append(0)
            genre_counts["(no genres listed)"] += 1
        else:
            n_genres_per_movie.append(len(g_list))
            genre_counts.update(g_list)
            if len(g_list) >= 2:
                for a, b in combinations(sorted(set(g_list)), 2):
                    pair_counts[f"{a} + {b}"] += 1

    movies["year"] = years
    movies["n_genres"] = np.array(n_genres_per_movie, dtype=np.int16)

    decades = (years.dropna() // 10 * 10).astype(int).value_counts().sort_index()
    stats = {
        "rows": n_movies,
        "unique_movie_ids": n_unique_ids,
        "duplicate_titles": n_dup_titles,
        "null_cells": int(movies[["movieId", "title", "genres"]].isna().sum().sum()),
        "titles_with_single_year": int(has_year.sum()),
        "titles_with_single_year_pct": round(float(has_year.mean() * 100), 2),
        "titles_with_year_range": range_titles,
        "titles_without_year": int((~has_year).sum()),
        "sample_titles_without_year": sample_no_year,
        "year_min": min_year,
        "year_max": max_year,
        "sample_years_before_1888": anomalous_old,
        "sample_years_after_2023": anomalous_new,
        "no_genres_listed_count": no_genre_count,
        "no_genres_listed_pct": round(no_genre_count / n_movies * 100, 2),
        "avg_genres_per_movie": round(float(np.mean(n_genres_per_movie)), 2),
        "genre_counts": dict(genre_counts.most_common()),
        "top_genre_pairs": dict(pair_counts.most_common(15)),
        "movies_per_decade": {str(int(k)): int(v) for k, v in decades.items()},
    }
    return stats, movies


def analyze_links(movie_ids: set[int]) -> dict:
    links = pd.read_csv(RAW_DIR / "links.csv", dtype=str)
    link_ids = set(links["movieId"].astype(int).tolist())
    return {
        "rows": int(len(links)),
        "unique_movie_ids": len(link_ids),
        "missing_imdb_id": int(links["imdbId"].isna().sum()),
        "missing_tmdb_id": int(links["tmdbId"].isna().sum()),
        "missing_tmdb_pct": round(float(links["tmdbId"].isna().mean() * 100), 2),
        "duplicate_imdb_id": int(links["imdbId"].dropna().duplicated().sum()),
        "duplicate_tmdb_id": int(links["tmdbId"].dropna().duplicated().sum()),
        "matches_movies_csv_exactly": link_ids == movie_ids,
    }


def analyze_tags() -> tuple[dict, set[int]]:
    total_rows = 0
    null_tags = 0
    empty_after_strip = 0
    exact_dups = 0
    prev_key = None
    is_sorted = True

    tag_counter: Counter[str] = Counter()
    movie_tag_counter: Counter[int] = Counter()
    user_set: set[int] = set()
    year_counter: Counter[int] = Counter()
    min_ts = 10**18
    max_ts = -1

    # Check exact (userId, movieId, normalized_tag) duplicates using hash set of tuples?
    # Better: check sort order and track exact dupes within same (userId, movieId) group!
    cur_pair = None
    cur_tags: set[str] = set()
    pair_dups = 0

    for chunk in pd.read_csv(
        RAW_DIR / "tags.csv",
        dtype={"userId": "int32", "movieId": "int32", "tag": "str", "timestamp": "int64"},
        chunksize=500_000,
    ):
        total_rows += len(chunk)
        u_arr = chunk["userId"].to_numpy()
        m_arr = chunk["movieId"].to_numpy()
        ts_arr = chunk["timestamp"].to_numpy()
        t_series = chunk["tag"]

        null_tags += int(t_series.isna().sum())
        user_set.update(np.unique(u_arr).tolist())
        min_ts = min(min_ts, int(ts_arr.min()))
        max_ts = max(max_ts, int(ts_arr.max()))

        # Yearly counts
        years = (
            pd.to_datetime(ts_arr, unit="s", utc=True).year.value_counts().to_dict()
        )
        for y, c in years.items():
            year_counter[int(y)] += int(c)

        # Clean tag strings
        norm_tags = t_series.fillna("").str.strip().str.lower().tolist()
        for u, m, t in zip(u_arr.tolist(), m_arr.tolist(), norm_tags):
            key = (u, m)
            if prev_key is not None and key < prev_key:
                is_sorted = False
            prev_key = key

            if not t:
                empty_after_strip += 1
                continue

            if key != cur_pair:
                cur_pair = key
                cur_tags = {t}
            else:
                if t in cur_tags:
                    pair_dups += 1
                else:
                    cur_tags.add(t)

            tag_counter[t] += 1
            movie_tag_counter[m] += 1

    tag_freqs = np.array(list(tag_counter.values()), dtype=np.int32)
    movie_tag_freqs = np.array(list(movie_tag_counter.values()), dtype=np.int32)

    stats = {
        "rows": total_rows,
        "null_tags": null_tags,
        "empty_or_whitespace_tags": empty_after_strip,
        "sorted_by_user_movie": is_sorted,
        "duplicate_user_movie_normalized_tag": pair_dups,
        "unique_users": len(user_set),
        "unique_movies_tagged": len(movie_tag_counter),
        "unique_normalized_tags": len(tag_counter),
        "singleton_tags": int((tag_freqs == 1).sum()),
        "singleton_tags_pct": round(float((tag_freqs == 1).mean() * 100), 2),
        "tags_ge_5_uses": int((tag_freqs >= 5).sum()),
        "tags_ge_20_uses": int((tag_freqs >= 20).sum()),
        "movies_with_ge_5_tags": int((movie_tag_freqs >= 5).sum()),
        "movies_with_ge_10_tags": int((movie_tag_freqs >= 10).sum()),
        "tags_per_movie_percentiles": pct_dict(movie_tag_freqs),
        "top_25_tags": dict(tag_counter.most_common(25)),
        "ts_min_utc": datetime.fromtimestamp(min_ts, timezone.utc).isoformat(),
        "ts_max_utc": datetime.fromtimestamp(max_ts, timezone.utc).isoformat(),
        "tags_per_year": {str(y): int(c) for y, c in sorted(year_counter.items())},
    }
    return stats, set(movie_tag_counter.keys())


def analyze_ratings() -> tuple[dict, dict]:
    total_rows = 0
    null_cells = 0
    rating_counts: Counter[float] = Counter()
    year_counts: Counter[int] = Counter()
    year_sums: Counter[int] = Counter()
    month_counts: Counter[str] = Counter()

    # Exact counts via dicts (200k users + 84k movies is tiny in memory)
    user_counts: dict[int, int] = {}
    movie_counts: dict[int, int] = {}
    movie_sums: dict[int, float] = {}

    sum_r = 0.0
    sum_r2 = 0.0
    min_ts = 10**18
    max_ts = -1

    # Verify sort order & adjacent duplicate (userId, movieId) pairs with O(1) memory
    prev_u = -1
    prev_m = -1
    is_sorted = True
    adjacent_dups = 0

    # Keep timestamps sampled (every 100th row = 320k ints = ~2.5 MB) for exact-ish split quantile estimation
    ts_samples = []

    for chunk in pd.read_csv(
        RAW_DIR / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
        chunksize=2_000_000,
    ):
        total_rows += len(chunk)
        null_cells += int(chunk.isna().sum().sum())

        u = chunk["userId"].to_numpy()
        m = chunk["movieId"].to_numpy()
        r = chunk["rating"].to_numpy()
        ts = chunk["timestamp"].to_numpy()

        # Sort & duplicate check across chunk boundary and within chunk
        if prev_u != -1:
            if u[0] < prev_u or (u[0] == prev_u and m[0] < prev_m):
                is_sorted = False
            elif u[0] == prev_u and m[0] == prev_m:
                adjacent_dups += 1
        u_diff = np.diff(u)
        m_diff = np.diff(m)
        if np.any((u_diff < 0) | ((u_diff == 0) & (m_diff < 0))):
            is_sorted = False
        adjacent_dups += int(np.sum((u_diff == 0) & (m_diff == 0)))
        prev_u = int(u[-1])
        prev_m = int(m[-1])

        # Global rating moments
        r_f64 = r.astype(np.float64)
        sum_r += float(r_f64.sum())
        sum_r2 += float(np.square(r_f64).sum())

        # Rating value distribution
        vals, cnts = np.unique(r, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            rating_counts[round(float(v), 1)] += int(c)

        # User counts
        u_vals, u_cnts = np.unique(u, return_counts=True)
        for uid, c in zip(u_vals.tolist(), u_cnts.tolist()):
            user_counts[uid] = user_counts.get(uid, 0) + int(c)

        # Movie counts and rating sums
        m_vals, m_inv, m_cnts = np.unique(m, return_inverse=True, return_counts=True)
        m_sums = np.bincount(m_inv, weights=r_f64)
        for mid, c, s in zip(m_vals.tolist(), m_cnts.tolist(), m_sums.tolist()):
            movie_counts[mid] = movie_counts.get(mid, 0) + int(c)
            movie_sums[mid] = movie_sums.get(mid, 0.0) + float(s)

        # Temporal aggregation
        min_ts = min(min_ts, int(ts.min()))
        max_ts = max(max_ts, int(ts.max()))
        ts_samples.append(ts[::100].copy())

        yrs = pd.to_datetime(ts, unit="s", utc=True).year.to_numpy()
        y_vals, y_inv, y_cnts = np.unique(yrs, return_inverse=True, return_counts=True)
        y_sums = np.bincount(y_inv, weights=r_f64)
        for y, c, s in zip(y_vals.tolist(), y_cnts.tolist(), y_sums.tolist()):
            year_counts[int(y)] += int(c)
            year_sums[int(y)] += float(s)

    mean_rating = sum_r / total_rows
    std_rating = float(np.sqrt(max(0.0, sum_r2 / total_rows - mean_rating**2)))

    u_arr = np.array(list(user_counts.values()), dtype=np.int32)
    m_ids = np.array(list(movie_counts.keys()), dtype=np.int32)
    m_cnt = np.array(list(movie_counts.values()), dtype=np.int32)
    m_sum = np.array([movie_sums[mid] for mid in m_ids], dtype=np.float64)
    m_mean = m_sum / m_cnt

    # Long-tail concentration
    m_cnt_sorted = np.sort(m_cnt)[::-1]
    cum_share = np.cumsum(m_cnt_sorted) / total_rows
    n_movies = len(m_cnt_sorted)
    top_1pct_share = float(cum_share[max(0, int(n_movies * 0.01) - 1)] * 100)
    top_5pct_share = float(cum_share[max(0, int(n_movies * 0.05) - 1)] * 100)
    top_10pct_share = float(cum_share[max(0, int(n_movies * 0.10) - 1)] * 100)

    # Candidate global temporal cutoffs from sampled timestamps
    ts_sample = np.concatenate(ts_samples)
    cutoffs = {}
    for q in [70, 80, 85, 90]:
        cut_ts = int(np.percentile(ts_sample, q))
        cutoffs[f"q{q}"] = {
            "timestamp": cut_ts,
            "utc": datetime.fromtimestamp(cut_ts, timezone.utc).strftime("%Y-%m-%d"),
        }

    # Global rating year stats
    yearly = {}
    for y in sorted(year_counts.keys()):
        c = year_counts[y]
        yearly[str(y)] = {"count": int(c), "mean_rating": round(year_sums[y] / c, 4)}

    # Small-sample bias stats: top-10 movies by raw mean (with >=1 vs >=100 vs >=1000 ratings)
    stats = {
        "rows": total_rows,
        "null_cells": null_cells,
        "sorted_by_user_movie": is_sorted,
        "duplicate_user_movie_pairs": adjacent_dups if is_sorted else None,
        "unique_users": len(user_counts),
        "unique_rated_movies": len(movie_counts),
        "matrix_density_pct": round(total_rows / (len(user_counts) * len(movie_counts)) * 100, 4),
        "matrix_sparsity_pct": round((1 - total_rows / (len(user_counts) * len(movie_counts))) * 100, 4),
        "rating_mean": round(mean_rating, 4),
        "rating_std": round(std_rating, 4),
        "rating_distribution": {f"{k:.1f}": int(v) for k, v in sorted(rating_counts.items())},
        "users_with_lt_20_ratings": int((u_arr < 20).sum()),
        "users_with_ge_20_ratings": int((u_arr >= 20).sum()),
        "users_with_ge_100_ratings": int((u_arr >= 100).sum()),
        "users_with_ge_500_ratings": int((u_arr >= 500).sum()),
        "users_with_ge_1000_ratings": int((u_arr >= 1000).sum()),
        "ratings_per_user_percentiles": pct_dict(u_arr),
        "movies_with_1_rating": int((m_cnt == 1).sum()),
        "movies_with_lt_5_ratings": int((m_cnt < 5).sum()),
        "movies_with_lt_10_ratings": int((m_cnt < 10).sum()),
        "movies_with_lt_20_ratings": int((m_cnt < 20).sum()),
        "movies_with_ge_50_ratings": int((m_cnt >= 50).sum()),
        "movies_with_ge_100_ratings": int((m_cnt >= 100).sum()),
        "movies_with_ge_500_ratings": int((m_cnt >= 500).sum()),
        "movies_with_ge_1000_ratings": int((m_cnt >= 1000).sum()),
        "ratings_per_movie_percentiles": pct_dict(m_cnt),
        "top_1pct_movies_rating_share_pct": round(top_1pct_share, 2),
        "top_5pct_movies_rating_share_pct": round(top_5pct_share, 2),
        "top_10pct_movies_rating_share_pct": round(top_10pct_share, 2),
        "movies_mean_5_0_count": int((np.isclose(m_mean, 5.0)).sum()),
        "movies_mean_5_0_max_votes": int(m_cnt[np.isclose(m_mean, 5.0)].max()) if np.any(np.isclose(m_mean, 5.0)) else 0,
        "ts_min_utc": datetime.fromtimestamp(min_ts, timezone.utc).isoformat(),
        "ts_max_utc": datetime.fromtimestamp(max_ts, timezone.utc).isoformat(),
        "temporal_cutoffs_approx": cutoffs,
        "yearly_stats": yearly,
    }
    arrays = {
        "rating_counts": rating_counts,
        "user_counts": u_arr,
        "movie_ids": m_ids,
        "movie_counts": m_cnt,
        "movie_means": m_mean,
        "yearly": yearly,
        "rated_movie_set": set(movie_counts.keys()),
    }
    return stats, arrays


def generate_plots(movie_stats: dict, movies_df: pd.DataFrame, rating_stats: dict, rating_arrays: dict) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_plots()

    # 1. Rating distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    dist = rating_stats["rating_distribution"]
    labels = list(dist.keys())
    counts_m = [v / 1e6 for v in dist.values()]
    bars = ax.bar(labels, counts_m, color=ACCENT_ALT, width=0.72, edgecolor=BG_COLOR)
    for bar, v in zip(bars, counts_m):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}M", ha="center", va="bottom", fontsize=8, color=TEXT_COLOR)
    ax.set_title("MovieLens 32M — Rating Distribution")
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Number of Ratings (Millions)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.savefig(FIGURES_DIR / "rating_distribution.png")
    plt.close(fig)

    # 2. Long-tail analysis (2 panels)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    u_arr = rating_arrays["user_counts"]
    m_cnt = rating_arrays["movie_counts"]

    axes[0].hist(np.log10(u_arr), bins=50, color=ACCENT_ALT, alpha=0.85, label="Users (ratings/user)")
    axes[0].hist(np.log10(m_cnt), bins=50, color=ACCENT, alpha=0.65, label="Movies (ratings/movie)")
    axes[0].set_title("Activity Skew (Log10 Scale)")
    axes[0].set_xlabel("log10(Number of Ratings)")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks([0, 1, 2, 3, 4, 5])
    axes[0].set_xticklabels(["1", "10", "100", "1K", "10K", "100K"])
    axes[0].legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    axes[0].grid(axis="y")

    m_sorted = np.sort(m_cnt)[::-1]
    cum_ratings = np.cumsum(m_sorted) / m_sorted.sum() * 100
    x_pct = np.linspace(0, 100, len(cum_ratings))
    axes[1].plot(x_pct, cum_ratings, color=ACCENT_GOLD, linewidth=2.2, label="Actual MovieLens 32M")
    axes[1].plot([0, 100], [0, 100], linestyle="--", color=MUTED_COLOR, linewidth=1.2, label="Uniform distribution")
    axes[1].axvline(10, color=ACCENT, linestyle=":", linewidth=1.2)
    axes[1].text(11.5, 25, f"Top 10% movies\n= {rating_stats['top_10pct_movies_rating_share_pct']:.1f}% of ratings", color=TEXT_COLOR, fontsize=9)
    axes[1].set_title("Movie Popularity Concentration")
    axes[1].set_xlabel("Top % of Rated Movies")
    axes[1].set_ylabel("Cumulative % of Ratings")
    axes[1].legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, loc="lower right")
    axes[1].grid(True)
    fig.savefig(FIGURES_DIR / "long_tail_analysis.png")
    plt.close(fig)

    # 3. Temporal trends (volume & mean rating)
    yearly = rating_arrays["yearly"]
    yrs = [int(y) for y in yearly.keys()]
    vols = [yearly[str(y)]["count"] / 1e6 for y in yrs]
    means = [yearly[str(y)]["mean_rating"] for y in yrs]

    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.bar(yrs, vols, color=ACCENT_ALT, alpha=0.8, label="Ratings (Millions)")
    ax1.set_xlabel("Year (UTC)")
    ax1.set_ylabel("Ratings Volume (Millions)", color=ACCENT_ALT)
    ax1.tick_params(axis="y", labelcolor=ACCENT_ALT)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    ax2 = ax1.twinx()
    ax2.plot(yrs, means, color=ACCENT_GOLD, marker="o", markersize=4, linewidth=2, label="Mean Rating")
    ax2.set_ylabel("Mean Rating (Stars)", color=ACCENT_GOLD)
    ax2.tick_params(axis="y", labelcolor=ACCENT_GOLD)
    ax2.set_ylim(3.0, 4.1)

    ax1.set_title("MovieLens 32M — Ratings Volume & Mean Rating Over Time (1995–2023)")
    fig.savefig(FIGURES_DIR / "temporal_trends.png")
    plt.close(fig)

    # 4. Genres analysis
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    g_items = list(movie_stats["genre_counts"].items())
    g_labels = [k for k, _ in g_items][::-1]
    g_vals = [v for _, v in g_items][::-1]
    colors = [ACCENT if lbl == "(no genres listed)" else ACCENT_ALT for lbl in g_labels]
    axes[0].barh(g_labels, g_vals, color=colors)
    axes[0].set_title("Movies by Genre")
    axes[0].set_xlabel("Number of Movies")
    axes[0].grid(axis="x")
    axes[0].set_axisbelow(True)

    ng_counts = movies_df["n_genres"].value_counts().sort_index()
    axes[1].bar(ng_counts.index.astype(str), ng_counts.values, color=ACCENT_GOLD)
    axes[1].set_title("Number of Genres per Movie")
    axes[1].set_xlabel("Genre Count (0 = '(no genres listed)')")
    axes[1].set_ylabel("Number of Movies")
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    fig.savefig(FIGURES_DIR / "genres_analysis.png")
    plt.close(fig)

    # 5. Small-sample bias (raw mean vs rating count)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(m_cnt), size=min(15000, len(m_cnt)), replace=False)
    ax.scatter(
        np.log10(m_cnt[sample_idx]),
        rating_arrays["movie_means"][sample_idx],
        alpha=0.28,
        s=10,
        color=ACCENT_ALT,
        edgecolors="none",
    )
    ax.axhline(rating_stats["rating_mean"], color=ACCENT_GOLD, linestyle="--", linewidth=1.4, label=f"Global mean ({rating_stats['rating_mean']:.2f})")
    ax.axvline(np.log10(50), color=ACCENT, linestyle=":", linewidth=1.4, label="50 ratings threshold")
    ax.set_title("Small-Sample Rating Variance (Sample of 15,000 Rated Movies)")
    ax.set_xlabel("Number of Ratings (log10 scale)")
    ax.set_ylabel("Raw Average Rating")
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["1", "10", "100", "1K", "10K", "100K"])
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, loc="lower right")
    ax.grid(True)
    fig.savefig(FIGURES_DIR / "small_sample_bias.png")
    plt.close(fig)

    # 6. Movies by release decade
    dec = movie_stats["movies_per_decade"]
    d_keys = [k for k in dec.keys() if 1900 <= int(k) <= 2020]
    d_vals = [dec[k] for k in d_keys]
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.bar([f"{k}s" for k in d_keys], d_vals, color=ACCENT_ALT)
    ax.set_title("Catalog Distribution by Release Decade (1900s–2020s)")
    ax.set_xlabel("Release Decade")
    ax.set_ylabel("Number of Movies")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.savefig(FIGURES_DIR / "release_years.png")
    plt.close(fig)


def write_markdown_report(summary: dict) -> None:
    m = summary["movies"]
    l = summary["links"]
    t = summary["tags"]
    r = summary["ratings"]
    o = summary["overlap"]

    md = f"""# MovieLens 32M — Exploratory Data Analysis Report

Generated automatically by `scripts/run_eda.py` (runtime: {summary['runtime_seconds']:.1f}s).

## 1. Dataset Overview & Integrity

| File | Rows | Key Quality Checks |
| --- | ---: | --- |
| `movies.csv` | {m['rows']:,} | {m['null_cells']} nulls; {m['duplicate_titles']:,} duplicate titles; {m['no_genres_listed_count']:,} ({m['no_genres_listed_pct']}%) with `(no genres listed)` |
| `links.csv` | {l['rows']:,} | Exact `movieId` match with `movies.csv`: **{l['matches_movies_csv_exactly']}**; missing `tmdbId`: {l['missing_tmdb_id']:,} ({l['missing_tmdb_pct']}%) |
| `tags.csv` | {t['rows']:,} | {t['null_tags']:,} null tags; {t['empty_or_whitespace_tags']:,} empty after strip; {t['duplicate_user_movie_normalized_tag']:,} duplicate `(user, movie, normalized_tag)` pairs |
| `ratings.csv` | {r['rows']:,} | {r['null_cells']} nulls; sorted by `(userId, movieId)`: **{r['sorted_by_user_movie']}**; duplicate `(userId, movieId)` pairs: **{r['duplicate_user_movie_pairs']}** |

## 2. Movie & Rating Overlap (Cold-Start Reality)

- Total movies in catalog: **{o['total_movies']:,}**
- Rated **and** tagged: **{o['rated_and_tagged']:,}**
- Rated only (no tags): **{o['rated_only']:,}**
- Tagged only (0 ratings — cold-start items): **{o['tagged_only']:,}**
- Neither rated nor tagged: **{o['neither']:,}**

## 3. Rating Behavior & Sparsity

- Unique users: **{r['unique_users']:,}** (all users have ≥20 ratings: **{r['users_with_lt_20_ratings'] == 0}**)
- Unique rated movies: **{r['unique_rated_movies']:,}**
- Matrix density: **{r['matrix_density_pct']}%** (sparsity: **{r['matrix_sparsity_pct']}%**)
- Global rating mean: **{r['rating_mean']}**, std: **{r['rating_std']}**
- Ratings per user percentiles: p10={r['ratings_per_user_percentiles']['p10']:.0f}, median={r['ratings_per_user_percentiles']['p50']:.0f}, p90={r['ratings_per_user_percentiles']['p90']:.0f}, p99={r['ratings_per_user_percentiles']['p99']:.0f}, max={r['ratings_per_user_percentiles']['p100']:.0f}
- Ratings per movie percentiles: p10={r['ratings_per_movie_percentiles']['p10']:.0f}, median={r['ratings_per_movie_percentiles']['p50']:.0f}, p90={r['ratings_per_movie_percentiles']['p90']:.0f}, p99={r['ratings_per_movie_percentiles']['p99']:.0f}, max={r['ratings_per_movie_percentiles']['p100']:.0f}

![Rating Distribution](figures/rating_distribution.png)

## 4. Long-Tail Popularity & Small-Sample Bias

- **{r['movies_with_1_rating']:,}** movies have only **1 rating**; **{r['movies_with_lt_5_ratings']:,}** have <5 ratings; **{r['movies_with_lt_20_ratings']:,}** have <20 ratings.
- **{r['movies_with_ge_100_ratings']:,}** movies have ≥100 ratings; **{r['movies_with_ge_1000_ratings']:,}** have ≥1,000 ratings.
- Popularity concentration: top **1%** of movies capture **{r['top_1pct_movies_rating_share_pct']}%**, top **5%** capture **{r['top_5pct_movies_rating_share_pct']}%**, and top **10%** capture **{r['top_10pct_movies_rating_share_pct']}%** of all ratings.
- **{r['movies_mean_5_0_count']:,}** movies have a raw average rating of **5.00** (max vote count among them: **{r['movies_mean_5_0_max_votes']}**). This quantitatively justifies using a Bayesian/weighted rating formula for the popularity baseline.

![Long-Tail Analysis](figures/long_tail_analysis.png)
![Small-Sample Bias](figures/small_sample_bias.png)

## 5. Genres & Release Years

- Titles ending in `(YYYY)`: **{m['titles_with_single_year']:,}** ({m['titles_with_single_year_pct']}%); without single year: **{m['titles_without_year']:,}** (range titles: {m['titles_with_year_range']:,}).
- Release year range parsed: **{m['year_min']}–{m['year_max']}**.
- Average genres per movie: **{m['avg_genres_per_movie']}**; `{m['no_genres_listed_count']:,}` movies have `(no genres listed)`.
- Top 5 genres: {", ".join(f"{k} ({v:,})" for k, v in list(m['genre_counts'].items())[:5])}.

![Genres Analysis](figures/genres_analysis.png)
![Release Years](figures/release_years.png)

## 6. Tags Quality & Coverage

- Unique normalized tags: **{t['unique_normalized_tags']:,}** across **{t['unique_movies_tagged']:,}** movies ({round(t['unique_movies_tagged'] / m['rows'] * 100, 1)}% catalog coverage).
- Singleton tags (used only once): **{t['singleton_tags']:,}** (**{t['singleton_tags_pct']}%**) — strong evidence that TF-IDF needs `min_df` filtering to drop noise.
- Tags with ≥5 uses: **{t['tags_ge_5_uses']:,}**; ≥20 uses: **{t['tags_ge_20_uses']:,}**.
- Movies with ≥5 tags: **{t['movies_with_ge_5_tags']:,}**; ≥10 tags: **{t['movies_with_ge_10_tags']:,}**.
- Date range: `{t['ts_min_utc'][:10]}` to `{t['ts_max_utc'][:10]}` (tags only begin in late 2005, 10 years after ratings).

## 7. Temporal Trends & Split Implications

- Ratings span `{r['ts_min_utc'][:10]}` to `{r['ts_max_utc'][:10]}`.
- Approximate global timestamp quantiles:
  - 70%: `{r['temporal_cutoffs_approx']['q70']['utc']}`
  - 80%: `{r['temporal_cutoffs_approx']['q80']['utc']}`
  - 85%: `{r['temporal_cutoffs_approx']['q85']['utc']}`
  - 90%: `{r['temporal_cutoffs_approx']['q90']['utc']}`

![Temporal Trends](figures/temporal_trends.png)

## 8. Key Decisions Informed for Milestone 2

1. **Temporal split strategy:** Use a **per-user chronological split** (latest interactions for val/test per user, e.g., 80% / 10% / 10% by timestamp within each user, or holdout latest $N$ positive interactions) so every evaluated user has training history while strictly enforcing future prediction (`max_train_ts <= min_val_ts <= min_test_ts` per user) and preventing leakage. Also evaluate **tags strictly from the training window** when building content TF-IDF features to avoid tag leakage.
2. **Duplicate & null cleanup:** `ratings.csv` has 0 nulls and exact duplicate check is recorded above. Drop 17 null/empty tags and deduplicate normalized `(userId, movieId, tag)` entries.
3. **Cold-start handling:** {o['tagged_only']:,} catalog movies have 0 ratings; these must gracefully fall back to content-based / genre similarity and popularity rather than failing in item-CF.
4. **Feature filtering:** Filter rare/singleton tags (`min_df >= 5` or `>= 10`) in TF-IDF to remove typo/personal noise while preserving high-signal tags.
5. **Memory efficiency:** Convert `ratings.csv` once to typed Parquet (`int32`, `float32`, `int64`) and build sparse CSR matrices in Milestone 2. For item-CF evaluation & serving, store top-K sparse neighbors rather than dense `N × N` matrices.
"""
    (REPORTS_DIR / "eda_report.md").write_text(md, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Analyzing movies.csv ...")
    movie_stats, movies_df = analyze_movies()
    all_movie_ids = set(movies_df["movieId"].tolist())

    print("2/4 Analyzing links.csv ...")
    link_stats = analyze_links(all_movie_ids)

    print("3/4 Analyzing tags.csv (chunked) ...")
    tag_stats, tagged_movie_ids = analyze_tags()

    print("4/4 Analyzing ratings.csv (chunked, 32M rows) ...")
    rating_stats, rating_arrays = analyze_ratings()
    rated_movie_ids = rating_arrays["rated_movie_set"]

    overlap = {
        "total_movies": len(all_movie_ids),
        "rated_and_tagged": len(rated_movie_ids & tagged_movie_ids),
        "rated_only": len(rated_movie_ids - tagged_movie_ids),
        "tagged_only": len(tagged_movie_ids - rated_movie_ids),
        "neither": len(all_movie_ids - (rated_movie_ids | tagged_movie_ids)),
    }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "movies": movie_stats,
        "links": link_stats,
        "tags": tag_stats,
        "ratings": rating_stats,
        "overlap": overlap,
    }

    print("Generating plots ...")
    generate_plots(movie_stats, movies_df, rating_stats, rating_arrays)

    summary["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary)

    print(f"Done in {summary['runtime_seconds']}s.")
    print(f"  Summary JSON: {REPORTS_DIR / 'eda_summary.json'}")
    print(f"  Report MD:    {REPORTS_DIR / 'eda_report.md'}")
    print(f"  Figures dir:  {FIGURES_DIR}")


if __name__ == "__main__":
    main()
