"""Health check contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    app: str
    version: str
    model: str
    model_enabled: bool
    knowledge_entries: int

