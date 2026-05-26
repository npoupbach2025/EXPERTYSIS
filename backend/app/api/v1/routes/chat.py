"""Chat endpoints."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends

from app.api.v1.dependencies import get_llm_service, get_logger
from app.schemas.chat import ChatRequest, ChatResponse, TaskOption, TaskOptionsResponse
from app.services.event_logger import EventLogger
from app.services.llm_service import LLMService
from app.services.prompts import TASK_DESCRIPTIONS, TASK_LABELS

router = APIRouter(tags=["chat"])


@router.get("/tasks", response_model=TaskOptionsResponse)
def task_options() -> TaskOptionsResponse:
    return TaskOptionsResponse(
        tasks=[
            TaskOption(id=task_id, label=TASK_LABELS[task_id], description=TASK_DESCRIPTIONS[task_id])
            for task_id in TASK_LABELS
        ],
        styles=["professionnel", "simple", "synthétique", "amical", "formel"],
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    llm: LLMService = Depends(get_llm_service),
    logger: EventLogger = Depends(get_logger),
) -> ChatResponse:
    conversation_id = request.conversation_id or str(uuid4())
    normalized_request = request.model_copy(update={"conversation_id": conversation_id})
    response = llm.generate(normalized_request)
    response.conversation_id = conversation_id

    logger.log_chat(
        {
            "conversation_id": conversation_id,
            "task": request.task,
            "message": request.message,
            "answer": response.answer,
            "model": response.model,
            "grounded": response.grounded,
            "escalate": response.escalate,
            "safety_flags": response.safety_flags,
            "response_time_ms": response.response_time_ms,
        }
    )
    return response

