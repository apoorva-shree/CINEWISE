"""Centralized configuration for CINEWISE data, ML, and backend layers."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application & ML pipeline configuration loaded from environment or defaults."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw" / "ml-32m"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"

    # Reproducibility & splitting
    random_seed: int = 42
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    relevance_threshold: float = 4.0
    eval_num_users: int = 5000
    chunk_size: int = 2_000_000

    # Content-based TF-IDF parameters
    min_tag_df: int = 5
    max_tag_features: int = 20_000
    max_title_features: int = 10_000
    genre_weight: float = 0.45
    tag_weight: float = 0.45
    title_weight: float = 0.10

    # Item-based CF parameters
    cf_top_k: int = 50
    cf_min_item_ratings: int = 10

    # Database & Auth (used from Milestone 9/10 onward)
    database_url: str = "postgresql+psycopg://cinewise:cinewise@localhost:5432/cinewise"
    jwt_secret_key: str = "dev-only-change-me-in-production-32bytes-min"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24
    tmdb_api_key: str = ""


settings = Settings()
