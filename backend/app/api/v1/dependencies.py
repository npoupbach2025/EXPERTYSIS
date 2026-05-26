"""Shared API dependencies."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.services.evaluation_service import EvaluationService
from app.services.event_logger import EventLogger
from app.services.guardrails import GuardrailService
from app.services.knowledge_base import KnowledgeBase
from app.services.llm_service import LLMService


@lru_cache(maxsize=1)
def get_guardrails() -> GuardrailService:
    return GuardrailService(get_settings())


@lru_cache(maxsize=1)
def get_knowledge() -> KnowledgeBase:
    return KnowledgeBase(get_settings().faq_path)


@lru_cache(maxsize=1)
def get_logger() -> EventLogger:
    return EventLogger(get_settings(), get_guardrails())


@lru_cache(maxsize=1)
def get_llm_service() -> LLMService:
    return LLMService(get_settings(), get_guardrails(), get_knowledge())


@lru_cache(maxsize=1)
def get_evaluation_service() -> EvaluationService:
    return EvaluationService(get_settings(), get_llm_service())

