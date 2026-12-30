"""Movie catalog search, filtering, details, and similar-movie endpoints."""

from __future__ import annotations

import math

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from cinewise.auth import decode_access_token
from cinewise.db import Movie, UserRating, WatchlistItem, get_db
from cinewise.schemas import (
    ExplanationOut,
    MovieDetail,
    MoviePage,
    RecommendationItem,
    SignalBreakdown,
)

from . import get_recommender, movie_to_summary

router = APIRouter(prefix="/api/v1/movies", tags=["movies"])
_opt_bearer = HTTPBearer(auto_error=False)

KNOWN_GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "IMAX",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def _optional_user_id(credentials: HTTPAuthorizationCredentials | None) -> int | None:
    if credentials is None or not credentials.credentials:
        return None
    try:
        payload = decode_access_token(credentials.credentials)
        return int(payload.get("sub", -1))
    except HTTPException:
        return None


@router.get("/genres", response_model=list[str])
def list_genres() -> list[str]:
    return KNOWN_GENRES


@router.get("", response_model=MoviePage)
def search_movies(
    q: str | None = Query(default=None, max_length=200),
    genre: str | None = Query(default=None, max_length=64),
    year_min: int | None = Query(default=None, ge=1874, le=2025),
    year_max: int | None = Query(default=None, ge=1874, le=2025),
    min_votes: int = Query(default=0, ge=0),
    sort: str = Query(default="popular", pattern=r"^(popular|rating|year|title)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> MoviePage:
    stmt = select(Movie)
    count_stmt = select(func.count(Movie.movie_id))

    if q and q.strip():
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(Movie.title.ilike(pattern))
        count_stmt = count_stmt.where(Movie.title.ilike(pattern))
    if genre and genre.strip():
        g_pat = f"%{genre.strip()}%"
        stmt = stmt.where(Movie.genres.ilike(g_pat))
        count_stmt = count_stmt.where(Movie.genres.ilike(g_pat))
    if year_min is not None:
        stmt = stmt.where(Movie.year >= year_min)
        count_stmt = count_stmt.where(Movie.year >= year_min)
    if year_max is not None:
        stmt = stmt.where(Movie.year <= year_max)
        count_stmt = count_stmt.where(Movie.year <= year_max)
    if min_votes > 0:
        stmt = stmt.where(Movie.rating_count >= min_votes)
        count_stmt = count_stmt.where(Movie.rating_count >= min_votes)

    if sort == "rating":
        stmt = stmt.order_by(desc(Movie.weighted_rating), desc(Movie.rating_count))
    elif sort == "year":
        stmt = stmt.order_by(desc(Movie.year), desc(Movie.rating_count))
    elif sort == "title":
        stmt = stmt.order_by(asc(Movie.title_clean))
    else:
        stmt = stmt.order_by(desc(Movie.rating_count), desc(Movie.weighted_rating))

    total = int(db.execute(count_stmt).scalar_one())
    offset = (page - 1) * page_size
    rows = db.execute(stmt.offset(offset).limit(page_size)).scalars().all()
    pages = max(1, math.ceil(total / page_size))

    return MoviePage(
        items=[movie_to_summary(m) for m in rows],
        total=total,
        page=page,
        page_size=page_size,
        pages=pages,
    )


@router.get("/{movie_id}", response_model=MovieDetail)
def get_movie_detail(
    movie_id: int,
    credentials: HTTPAuthorizationCredentials | None = Depends(_opt_bearer),
    db: Session = Depends(get_db),
) -> MovieDetail:
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found.")

    uid = _optional_user_id(credentials)
    user_rating = None
    in_watchlist = False
    if uid is not None and uid > 0:
        ur = db.execute(
            select(UserRating.rating).where(UserRating.user_id == uid, UserRating.movie_id == movie_id)
        ).scalar_one_or_none()
        user_rating = float(ur) if ur is not None else None
        wl = db.execute(
            select(WatchlistItem.id).where(WatchlistItem.user_id == uid, WatchlistItem.movie_id == movie_id)
        ).scalar_one_or_none()
        in_watchlist = wl is not None

    base = movie_to_summary(movie)
    return MovieDetail(
        **base.model_dump(),
        top_tags=[t for t in movie.top_tags.split("|") if t] if movie.top_tags else [],
        user_rating=user_rating,
        in_watchlist=in_watchlist,
    )


@router.get("/{movie_id}/similar", response_model=list[RecommendationItem])
def get_similar_movies(
    movie_id: int,
    request: Request,
    k: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> list[RecommendationItem]:
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Movie not found.")

    rec = get_recommender(request)
    raw_items = rec.recommend_similar_movies(movie.m_idx, k=k)
    if not raw_items:
        return []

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
    return out
