"""Personalized, popular, and feedback-driven recommendation endpoints."""

from __future__ import annotations

from collections import Counter

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from cinewise.auth import get_current_user
from cinewise.db import Interaction, Movie, User, get_db
from cinewise.personalization import build_user_history, parse_preferred_genres, serialize_preferred_genres
from cinewise.schemas import (
    ExplanationOut,
    FeedbackRequest,
    OnboardingRequest,
    RecommendationItem,
    RecommendationResponse,
    SignalBreakdown,
)

from . import get_recommender, movie_to_summary

router = APIRouter(prefix="/api/v1/recommendations", tags=["recommendations"])


@router.get("/popular", response_model=list[RecommendationItem])
def get_popular_movies(
    request: Request,
    k: int = Query(default=20, ge=1, le=100),
    strategy: str = Query(default="weighted_rating", pattern=r"^(weighted_rating|count)$"),
    genre: str | None = Query(default=None, max_length=64),
    db: Session = Depends(get_db),
) -> list[RecommendationItem]:
    rec = get_recommender(request)
    pop_model = rec.pop_wr if strategy == "weighted_rating" else rec.pop_count

    if genre and genre.strip():
        # Filter candidate catalog by genre, ordered by selected popularity score
        q = (
            select(Movie)
            .where(Movie.genres.ilike(f"%{genre.strip()}%"))
            .order_by(
                Movie.weighted_rating.desc()
                if strategy == "weighted_rating"
                else Movie.rating_count.desc()
            )
            .limit(k)
        )
        rows = db.execute(q).scalars().all()
        return [
            RecommendationItem(
                movie=movie_to_summary(m),
                score=round(float(m.weighted_rating if strategy == "weighted_rating" else m.rating_count), 4),
                signal_breakdown=SignalBreakdown(cf=0.0, content=0.0, popularity=1.0),
                explanation=ExplanationOut(
                    reason=f"Top {genre.strip()} movie ({m.rating_count:,} ratings, {m.mean_rating:.1f}★ avg)",
                    strategy=f"popular_{strategy}",
                    shared_genres=[genre.strip()],
                ),
            )
            for m in rows
        ]

    top_idx, top_sc = pop_model.recommend_top_k(k=k)
    mids = [int(rec.movie_ids[int(i)]) for i in top_idx]
    movies_map = {
        m.movie_id: m
        for m in db.execute(select(Movie).where(Movie.movie_id.in_(mids))).scalars().all()
    }
    out: list[RecommendationItem] = []
    for i, sc in zip(top_idx, top_sc):
        mid = int(rec.movie_ids[int(i)])
        m = movies_map.get(mid)
        if m is None:
            continue
        out.append(
            RecommendationItem(
                movie=movie_to_summary(m),
                score=round(float(sc), 4),
                signal_breakdown=SignalBreakdown(cf=0.0, content=0.0, popularity=1.0),
                explanation=ExplanationOut(
                    reason=f"Popular acclaimed pick ({m.rating_count:,} ratings, {m.mean_rating:.1f}★ avg)",
                    strategy=f"popular_{strategy}",
                ),
            )
        )
    return out


@router.get("/personalized", response_model=RecommendationResponse)
def get_personalized_recommendations(
    request: Request,
    k: int = Query(default=20, ge=1, le=50),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RecommendationResponse:
    rec = get_recommender(request)
    items_idx, ratings_arr, disliked_idx = build_user_history(db, current_user.id)
    pref_genres = parse_preferred_genres(current_user.preferred_genres)

    raw_items = rec.recommend_for_user(
        item_indices=items_idx,
        ratings=ratings_arr,
        k=k,
        disliked_indices=disliked_idx,
        preferred_genres=pref_genres,
    )
    if not raw_items:
        return RecommendationResponse(strategy="empty", total_ratings_used=len(items_idx), items=[])

    cand_ids = [r["movieId"] for r in raw_items]
    movies_map = {
        m.movie_id: m
        for m in db.execute(select(Movie).where(Movie.movie_id.in_(cand_ids))).scalars().all()
    }
    out: list[RecommendationItem] = []
    for r in raw_items:
        m = movies_map.get(r["movieId"])
        if m is None:
            continue
        out.append(
            RecommendationItem(
                movie=movie_to_summary(m),
                score=r["score"],
                signal_breakdown=SignalBreakdown(**r["signal_breakdown"]),
                explanation=ExplanationOut(**r["explanation"]),
            )
        )

    strategy = out[0].explanation.strategy if out else "cold_start_popularity"
    return RecommendationResponse(
        strategy=strategy,
        total_ratings_used=len(items_idx),
        items=out,
    )


@router.post("/onboarding", response_model=RecommendationResponse, status_code=status.HTTP_201_CREATED)
def submit_onboarding(
    payload: OnboardingRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RecommendationResponse:
    """Save a new user's liked seed movies (5-10 recommended) and return instant recs."""
    unique_ids = list(dict.fromkeys(payload.movie_ids))
    movies = db.execute(select(Movie).where(Movie.movie_id.in_(unique_ids))).scalars().all()
    if not movies:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="None of the selected movie IDs were found.",
        )

    existing_likes = set(
        db.execute(
            select(Interaction.movie_id).where(
                Interaction.user_id == current_user.id,
                Interaction.movie_id.in_([m.movie_id for m in movies]),
                Interaction.event_type == "like",
            )
        ).scalars().all()
    )

    genre_counter: Counter[str] = Counter()
    for m in movies:
        if m.genres:
            for g in m.genres.split("|"):
                if g.strip():
                    genre_counter[g.strip()] += 1
        if m.movie_id not in existing_likes:
            db.add(
                Interaction(
                    user_id=current_user.id,
                    movie_id=m.movie_id,
                    event_type="like",
                    value=1.0,
                )
            )

    # Seed preferred_genres from top genres of selected onboarding movies if unset
    if not parse_preferred_genres(current_user.preferred_genres) and genre_counter:
        top_genres = [g for g, _ in genre_counter.most_common(4)]
        current_user.preferred_genres = serialize_preferred_genres(top_genres)
        db.add(current_user)

    db.commit()
    return get_personalized_recommendations(
        request=request,
        k=payload.k,
        current_user=current_user,
        db=db,
    )


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
def submit_feedback(
    payload: FeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    movie = db.get(Movie, payload.movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found.")

    event = Interaction(
        user_id=current_user.id,
        movie_id=payload.movie_id,
        event_type=payload.action,
        value=1.0 if payload.action == "like" else -1.0,
    )
    db.add(event)
    db.commit()
    return {
        "status": "recorded",
        "movie_id": payload.movie_id,
        "action": payload.action,
        "message": "Preference profile updated for subsequent recommendations.",
    }
