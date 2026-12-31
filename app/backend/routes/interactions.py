"""User ratings, watchlist, and interaction history endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from cinewise.auth import get_current_user
from cinewise.db import Interaction, Movie, User, UserRating, WatchlistItem, get_db
from cinewise.schemas import InteractionOut, RatingOut, RatingRequest, WatchlistOut, WatchlistUpdate

from . import movie_to_summary

router = APIRouter(prefix="/api/v1", tags=["interactions"])


@router.post("/ratings", response_model=RatingOut, status_code=status.HTTP_201_CREATED)
def rate_movie(
    payload: RatingRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RatingOut:
    movie = db.get(Movie, payload.movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found.")

    existing = db.execute(
        select(UserRating).where(
            UserRating.user_id == current_user.id,
            UserRating.movie_id == payload.movie_id,
        )
    ).scalar_one_or_none()
    if existing is None:
        existing = UserRating(
            user_id=current_user.id,
            movie_id=payload.movie_id,
            rating=payload.rating,
        )
        db.add(existing)
    else:
        existing.rating = payload.rating

    db.add(
        Interaction(
            user_id=current_user.id,
            movie_id=payload.movie_id,
            event_type="rate",
            value=payload.rating,
        )
    )
    db.commit()
    db.refresh(existing)
    return RatingOut(
        movie=movie_to_summary(movie),
        rating=existing.rating,
        updated_at=existing.updated_at,
    )


@router.delete("/ratings/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rating(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    existing = db.execute(
        select(UserRating).where(
            UserRating.user_id == current_user.id,
            UserRating.movie_id == movie_id,
        )
    ).scalar_one_or_none()
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rating not found.")
    db.delete(existing)
    db.commit()


@router.get("/ratings", response_model=list[RatingOut])
def list_ratings(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[RatingOut]:
    rows = db.execute(
        select(UserRating, Movie)
        .join(Movie, Movie.movie_id == UserRating.movie_id)
        .where(UserRating.user_id == current_user.id)
        .order_by(UserRating.updated_at.desc())
    ).all()
    return [
        RatingOut(movie=movie_to_summary(m), rating=ur.rating, updated_at=ur.updated_at)
        for ur, m in rows
    ]


@router.post("/watchlist/{movie_id}", response_model=WatchlistOut, status_code=status.HTTP_201_CREATED)
def add_to_watchlist(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WatchlistOut:
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found.")

    existing = db.execute(
        select(WatchlistItem).where(
            WatchlistItem.user_id == current_user.id,
            WatchlistItem.movie_id == movie_id,
        )
    ).scalar_one_or_none()
    if existing is None:
        existing = WatchlistItem(user_id=current_user.id, movie_id=movie_id)
        db.add(existing)
        db.add(
            Interaction(
                user_id=current_user.id,
                movie_id=movie_id,
                event_type="watchlist_add",
                value=None,
            )
        )
        db.commit()
        db.refresh(existing)
    return WatchlistOut(
        movie=movie_to_summary(movie),
        watched=existing.watched,
        watched_at=existing.watched_at,
        added_at=existing.added_at,
    )


@router.patch("/watchlist/{movie_id}", response_model=WatchlistOut)
def update_watchlist_status(
    movie_id: int,
    payload: WatchlistUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WatchlistOut:
    existing = db.execute(
        select(WatchlistItem).where(
            WatchlistItem.user_id == current_user.id,
            WatchlistItem.movie_id == movie_id,
        )
    ).scalar_one_or_none()
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not in watchlist.")
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found.")

    existing.watched = payload.watched
    existing.watched_at = datetime.now(timezone.utc) if payload.watched else None
    db.add(
        Interaction(
            user_id=current_user.id,
            movie_id=movie_id,
            event_type="watched" if payload.watched else "unwatched",
            value=None,
        )
    )
    db.commit()
    db.refresh(existing)
    return WatchlistOut(
        movie=movie_to_summary(movie),
        watched=existing.watched,
        watched_at=existing.watched_at,
        added_at=existing.added_at,
    )


@router.delete("/watchlist/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_from_watchlist(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    existing = db.execute(
        select(WatchlistItem).where(
            WatchlistItem.user_id == current_user.id,
            WatchlistItem.movie_id == movie_id,
        )
    ).scalar_one_or_none()
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not in watchlist.")
    db.delete(existing)
    db.add(
        Interaction(
            user_id=current_user.id,
            movie_id=movie_id,
            event_type="watchlist_remove",
            value=None,
        )
    )
    db.commit()


@router.get("/watchlist", response_model=list[WatchlistOut])
def list_watchlist(
    watched: bool | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[WatchlistOut]:
    stmt = (
        select(WatchlistItem, Movie)
        .join(Movie, Movie.movie_id == WatchlistItem.movie_id)
        .where(WatchlistItem.user_id == current_user.id)
    )
    if watched is not None:
        stmt = stmt.where(WatchlistItem.watched == watched)
    rows = db.execute(stmt.order_by(WatchlistItem.added_at.desc())).all()
    return [
        WatchlistOut(
            movie=movie_to_summary(m),
            watched=w.watched,
            watched_at=w.watched_at,
            added_at=w.added_at,
        )
        for w, m in rows
    ]


@router.get("/history", response_model=list[InteractionOut])
def list_history(
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[InteractionOut]:
    rows = db.execute(
        select(Interaction, Movie.title)
        .join(Movie, Movie.movie_id == Interaction.movie_id)
        .where(Interaction.user_id == current_user.id)
        .order_by(Interaction.created_at.desc(), Interaction.id.desc())
        .limit(limit)
    ).all()
    return [
        InteractionOut(
            id=ev.id,
            movie_id=ev.movie_id,
            title=title,
            event_type=ev.event_type,
            value=ev.value,
            created_at=ev.created_at,
        )
        for ev, title in rows
    ]
