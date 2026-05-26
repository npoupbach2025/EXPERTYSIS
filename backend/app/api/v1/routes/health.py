"""Health endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.v1.dependencies import get_knowledge
from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse
from app.services.knowledge_base import KnowledgeBase

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_settings),
    knowledge: KnowledgeBase = Depends(get_knowledge),
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        model=settings.model_name,
        model_enabled=settings.enable_model,
        knowledge_entries=knowledge.count(),
    )

