"""Knowledge-base endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.v1.dependencies import get_knowledge
from app.schemas.knowledge import KnowledgeResponse
from app.services.knowledge_base import KnowledgeBase

router = APIRouter(tags=["knowledge"])


@router.get("/knowledge", response_model=KnowledgeResponse)
def list_knowledge(knowledge: KnowledgeBase = Depends(get_knowledge)) -> KnowledgeResponse:
    entries = knowledge.all_sources()
    return KnowledgeResponse(entries=entries, count=len(entries))

