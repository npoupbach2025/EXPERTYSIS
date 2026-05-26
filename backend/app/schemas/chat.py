"""Chat request and response contracts."""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


TaskType = Literal[
    "question_answering",
    "support",
    "cybersecurity",
    "rewriting",
    "generation",
    "completion",
]

StyleType = Literal["professionnel", "simple", "synthétique", "amical", "formel"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=2, max_length=2000)
    task: TaskType = "question_answering"
    style: StyleType = "professionnel"
    conversation_id: str | None = Field(default=None, max_length=80)
    use_knowledge_base: bool = True

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str) -> str:
        normalized = " ".join(value.strip().split())
        if len(normalized) < 2:
            raise ValueError("Le message est trop court.")
        return normalized

    @field_validator("conversation_id")
    @classmethod
    def normalize_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    answer: str
    score: float = Field(..., ge=0, le=1)
    tags: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(default_factory=lambda: str(uuid4()))
    answer: str
    task: TaskType
    model: str
    grounded: bool
    escalate: bool
    safety_flags: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    response_time_ms: int


class TaskOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: TaskType
    label: str
    description: str


class TaskOptionsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[TaskOption]
    styles: list[StyleType]

