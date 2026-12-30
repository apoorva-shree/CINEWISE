"""Shared FastAPI route helpers and router exports."""

from __future__ import annotations

from fastapi import Request

from cinewise.db import Movie
from cinewise.recommenders import HybridRecommender
from cinewise.schemas import MovieSummary


def movie_to_summary(m: Movie) -> MovieSummary:
    return MovieSummary(
        movie_id=m.movie_id,
        title=m.title,
        title_clean=m.title_clean,
        year=m.year,
        genres=[g for g in m.genres.split("|") if g] if m.genres else [],
        imdb_id=m.imdb_id,
        tmdb_id=m.tmdb_id,
        rating_count=m.rating_count,
        mean_rating=round(float(m.mean_rating), 2),
        weighted_rating=round(float(m.weighted_rating), 3),
    )


def get_recommender(request: Request) -> HybridRecommender:
    return request.app.state.recommender
