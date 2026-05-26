"""Knowledge base contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .chat import Source


class KnowledgeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entries: list[Source]
    count: int

