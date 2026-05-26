"""Evaluation contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    architecture: str
    expected_quality: int = Field(..., ge=1, le=5)
    expected_speed: int = Field(..., ge=1, le=5)
    expected_cost: int = Field(..., ge=1, le=5)
    integration: int = Field(..., ge=1, le=5)
    cybersecurity_fit: int = Field(..., ge=1, le=5)
    decision: str
    justification: str


class ModelCardsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelCard]
    retained_model: str


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_examples: int = Field(default=8, ge=1, le=30)


class EvaluatedExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    task: str
    prompt: str
    answer: str
    keyword_score: float = Field(..., ge=0, le=1)
    response_time_ms: int


class EvaluationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    examples: list[EvaluatedExample]
    average_keyword_score: float = Field(..., ge=0, le=1)
    average_response_time_ms: int
    global_score: float = Field(..., ge=0, le=5)
    decision: str

