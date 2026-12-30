"""FastAPI application entrypoint for CINEWISE."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from cinewise.config import settings
from cinewise.db import get_db, init_db
from cinewise.recommenders import HybridRecommender

from .routes import analytics, auth, interactions, movies, recommendations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("cinewise.api")


def create_app(
    recommender: HybridRecommender | None = None,
    init_database: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if init_database:
            init_db()
        if recommender is not None:
            app.state.recommender = recommender
            logger.info("Using injected recommender instance.")
        else:
            logger.info("Loading ML artifacts from %s and %s...", settings.processed_dir, settings.models_dir)
            app.state.recommender = HybridRecommender.load_from_artifacts(
                processed_dir=settings.processed_dir,
                models_dir=settings.models_dir,
            )
            logger.info("CINEWISE recommender loaded (%d catalog movies).", app.state.recommender.n_movies)
        yield

    app = FastAPI(
        title="CINEWISE API",
        description="Intelligent hybrid movie recommendation platform powered by MovieLens 32M.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    @app.get("/health", tags=["system"])
    def health(request: Request, db: Session = Depends(get_db)) -> dict:
        db_ok = False
        try:
            db.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False
        rec_ready = hasattr(request.app.state, "recommender") and request.app.state.recommender is not None
        return {
            "status": "ok" if (db_ok and rec_ready) else "degraded",
            "database": "ok" if db_ok else "error",
            "recommender_loaded": rec_ready,
            "catalog_size": request.app.state.recommender.n_movies if rec_ready else 0,
        }

    app.include_router(auth.router)
    app.include_router(movies.router)
    app.include_router(recommendations.router)
    app.include_router(interactions.router)
    app.include_router(analytics.router)
    return app


app = create_app()
