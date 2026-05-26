"""Feedback endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.api.v1.dependencies import get_logger
from app.schemas.feedback import FeedbackRequest, FeedbackResponse
from app.services.event_logger import EventLogger

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def store_feedback(
    request: FeedbackRequest,
    logger: EventLogger = Depends(get_logger),
) -> FeedbackResponse:
    logger.log_feedback(request.model_dump())
    return FeedbackResponse(status="created", stored=True)

