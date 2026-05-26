"""API v1 router composition."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.routes import chat, evaluation, feedback, health, knowledge

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(chat.router)
api_router.include_router(knowledge.router)
api_router.include_router(feedback.router)
api_router.include_router(evaluation.router)

