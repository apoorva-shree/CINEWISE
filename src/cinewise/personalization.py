"""Live user preference profiling & feedback integration (no retraining needed)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from cinewise.db import Interaction, Movie, User, UserRating, WatchlistItem


def build_user_history(
    db: Session,
    user_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build live `(item_indices, ratings, disliked_indices)` arrays from PostgreSQL.

    Combines:
    - Explicit star ratings from `user_ratings`.
    - Explicit `like` feedback (treated as 4.5★ if the movie isn't already rated).
    - Explicit `dislike` feedback (passed separately to exclude & softly penalize
      similar movies immediately).
    """
    rated_rows = db.execute(
        select(Movie.m_idx, UserRating.movie_id, UserRating.rating)
        .join(Movie, Movie.movie_id == UserRating.movie_id)
        .where(UserRating.user_id == user_id)
    ).all()

    feedback_rows = db.execute(
        select(Movie.m_idx, Interaction.movie_id, Interaction.event_type)
        .join(Movie, Movie.movie_id == Interaction.movie_id)
        .where(
            Interaction.user_id == user_id,
            Interaction.event_type.in_(["like", "dislike"]),
        )
        .order_by(Interaction.created_at.asc(), Interaction.id.asc())
    ).all()

    # Keep the latest explicit feedback per movie
    latest_fb: dict[int, str] = {}
    for m_idx, _, event_type in feedback_rows:
        latest_fb[int(m_idx)] = str(event_type)

    rated_map: dict[int, float] = {int(m_idx): float(r) for m_idx, _, r in rated_rows}
    disliked: set[int] = {m for m, fb in latest_fb.items() if fb == "dislike"}

    # Add unrated likes as soft positive signal (4.5★)
    for m, fb in latest_fb.items():
        if fb == "like" and m not in rated_map:
            rated_map[m] = 4.5

    # Exclude explicitly disliked movies from positive history seeds as well
    for m in disliked:
        rated_map.pop(m, None)

    items = np.array(list(rated_map.keys()), dtype=np.int32)
    ratings = np.array(list(rated_map.values()), dtype=np.float32)
    disliked_arr = np.array(sorted(disliked), dtype=np.int32)
    return items, ratings, disliked_arr


def parse_preferred_genres(raw: str) -> list[str]:
    if not raw:
        return []
    return [g.strip() for g in raw.split("|") if g.strip()]


def serialize_preferred_genres(genres: list[str]) -> str:
    seen: list[str] = []
    for g in genres:
        clean = g.strip()
        if clean and clean not in seen:
            seen.append(clean)
    return "|".join(seen)


def compute_user_analytics(db: Session, user: User, warm_threshold: int = 5) -> dict[str, Any]:
    """Compute real preference analytics directly from persisted database records."""
    rating_rows = db.execute(
        select(UserRating.rating, Movie.genres)
        .join(Movie, Movie.movie_id == UserRating.movie_id)
        .where(UserRating.user_id == user.id)
    ).all()

    watchlist_count = len(
        db.execute(select(WatchlistItem.id).where(WatchlistItem.user_id == user.id)).all()
    )

    fb_rows = db.execute(
        select(Interaction.movie_id, Interaction.event_type)
        .where(
            Interaction.user_id == user.id,
            Interaction.event_type.in_(["like", "dislike"]),
        )
        .order_by(Interaction.created_at.asc(), Interaction.id.asc())
    ).all()
    latest_fb: dict[int, str] = {int(mid): str(ev) for mid, ev in fb_rows}
    likes_count = sum(1 for v in latest_fb.values() if v == "like")
    dislikes_count = sum(1 for v in latest_fb.values() if v == "dislike")

    genre_counter: Counter[str] = Counter()
    rating_counter: Counter[str] = Counter()
    total = len(rating_rows)
    sum_r = 0.0
    for r, gs in rating_rows:
        sum_r += float(r)
        rating_counter[f"{float(r):.1f}"] += 1
        if gs:
            for g in gs.split("|"):
                if g.strip():
                    genre_counter[g.strip()] += 1

    if total == 0:
        stage = "cold_start"
    elif total < warm_threshold:
        stage = "warm_start"
    else:
        stage = "personalized"

    return {
        "stage": stage,
        "total_ratings": total,
        "avg_rating": round(sum_r / total, 2) if total > 0 else 0.0,
        "watchlist_count": watchlist_count,
        "likes_count": likes_count,
        "dislikes_count": dislikes_count,
        "preferred_genres": parse_preferred_genres(user.preferred_genres),
        "genre_distribution": dict(genre_counter.most_common(12)),
        "rating_distribution": dict(sorted(rating_counter.items(), key=lambda x: float(x[0]))),
    }
