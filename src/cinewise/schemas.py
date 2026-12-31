"""Pydantic v2 request and response schemas for the CINEWISE REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --- Auth & User ---
class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=6, max_length=128)
    preferred_genres: list[str] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def check_email(cls, v: str) -> str:
        text = v.strip().lower()
        if "@" not in text or "." not in text.split("@")[-1]:
            raise ValueError("Invalid email address.")
        return text


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class PreferencesUpdate(BaseModel):
    preferred_genres: list[str] = Field(default_factory=list, max_length=10)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    preferred_genres: list[str]
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# --- Movies ---
class MovieSummary(BaseModel):
    movie_id: int
    title: str
    title_clean: str
    year: int | None
    genres: list[str]
    imdb_id: str | None = None
    tmdb_id: str | None = None
    rating_count: int
    mean_rating: float
    weighted_rating: float


class MovieDetail(MovieSummary):
    top_tags: list[str] = Field(default_factory=list)
    user_rating: float | None = None
    in_watchlist: bool = False


class MoviePage(BaseModel):
    items: list[MovieSummary]
    total: int
    page: int
    page_size: int
    pages: int


# --- Recommendations ---
class SignalBreakdown(BaseModel):
    cf: float
    content: float
    popularity: float
    svd: float | None = None


class ExplanationOut(BaseModel):
    reason: str
    strategy: str
    seed_movie: dict[str, Any] | None = None
    shared_genres: list[str] = Field(default_factory=list)
    shared_tags: list[str] = Field(default_factory=list)


class RecommendationItem(BaseModel):
    movie: MovieSummary
    score: float
    signal_breakdown: SignalBreakdown
    explanation: ExplanationOut


class RecommendationResponse(BaseModel):
    strategy: str
    total_ratings_used: int
    items: list[RecommendationItem]


class FeedbackRequest(BaseModel):
    movie_id: int = Field(gt=0)
    action: Literal["like", "dislike"]


class OnboardingRequest(BaseModel):
    movie_ids: list[int] = Field(min_length=1, max_length=20)
    k: int = Field(default=15, ge=1, le=50)


# --- Interactions ---
class RatingRequest(BaseModel):
    movie_id: int = Field(gt=0)
    rating: float = Field(ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def check_half_star(cls, v: float) -> float:
        if abs(v * 2 - round(v * 2)) > 1e-6:
            raise ValueError("Rating must be in 0.5-star increments.")
        return round(v * 2) / 2.0


class RatingOut(BaseModel):
    movie: MovieSummary
    rating: float
    updated_at: datetime


class WatchlistUpdate(BaseModel):
    watched: bool


class WatchlistOut(BaseModel):
    movie: MovieSummary
    watched: bool = False
    watched_at: datetime | None = None
    added_at: datetime


class InteractionOut(BaseModel):
    id: int
    movie_id: int
    title: str
    event_type: str
    value: float | None
    created_at: datetime


# --- Analytics ---
class AnalyticsOut(BaseModel):
    stage: str  # cold_start | warm_start | personalized
    total_ratings: int
    avg_rating: float
    watchlist_count: int
    likes_count: int
    dislikes_count: int
    preferred_genres: list[str]
    genre_distribution: dict[str, int]
    rating_distribution: dict[str, int]
