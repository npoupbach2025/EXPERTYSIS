"""Feedback contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(..., min_length=1, max_length=80)
    rating: int = Field(..., ge=1, le=5)
    useful: bool | None = None
    comment: str | None = Field(default=None, max_length=500)

    @field_validator("comment")
    @classmethod
    def normalize_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = " ".join(value.strip().split())
        return normalized or None


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    stored: bool

