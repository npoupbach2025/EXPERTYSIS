"""JSONL event logging with basic redaction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.services.guardrails import GuardrailService


class EventLogger:
    def __init__(self, settings: Settings, guardrails: GuardrailService) -> None:
        self.settings = settings
        self.guardrails = guardrails
        self.settings.log_dir.mkdir(parents=True, exist_ok=True)

    def log_chat(self, payload: dict[str, Any]) -> None:
        safe_payload = dict(payload)
        for key in ("message", "answer"):
            if key in safe_payload and isinstance(safe_payload[key], str):
                safe_payload[key] = self.guardrails.redact_for_logs(safe_payload[key])
        self._append("conversations.jsonl", safe_payload)

    def log_feedback(self, payload: dict[str, Any]) -> None:
        safe_payload = dict(payload)
        if isinstance(safe_payload.get("comment"), str):
            safe_payload["comment"] = self.guardrails.redact_for_logs(safe_payload["comment"])
        self._append("feedback.jsonl", safe_payload)

    def _append(self, filename: str, payload: dict[str, Any]) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        path = Path(self.settings.log_dir) / filename
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

