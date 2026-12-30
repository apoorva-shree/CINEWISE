"""User preference analytics and real offline model evaluation metrics endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from cinewise.auth import get_current_user
from cinewise.config import settings
from cinewise.db import User, get_db
from cinewise.personalization import compute_user_analytics
from cinewise.schemas import AnalyticsOut

from . import get_recommender

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


@router.get("/me", response_model=AnalyticsOut)
def my_analytics(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalyticsOut:
    rec = get_recommender(request)
    stats = compute_user_analytics(db, current_user, warm_threshold=rec.warm_start_threshold)
    return AnalyticsOut(**stats)


@router.get("/model-metrics")
def model_metrics() -> dict[str, Any]:
    eval_path = settings.reports_dir / "final_evaluation.json"
    if not eval_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation metrics report not generated yet.",
        )
    return json.loads(eval_path.read_text(encoding="utf-8"))
