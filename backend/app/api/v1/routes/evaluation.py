"""Evaluation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.v1.dependencies import get_evaluation_service
from app.schemas.evaluation import EvaluationRequest, EvaluationResponse, ModelCardsResponse
from app.services.evaluation_service import EvaluationService

router = APIRouter(tags=["evaluation"])


@router.get("/evaluation/models", response_model=ModelCardsResponse)
def model_cards(service: EvaluationService = Depends(get_evaluation_service)) -> ModelCardsResponse:
    return ModelCardsResponse(models=service.model_cards(), retained_model="google/flan-t5-small")


@router.post("/evaluation/run", response_model=EvaluationResponse)
def run_evaluation(
    request: EvaluationRequest,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationResponse:
    return service.evaluate_current_model(max_examples=request.max_examples)

