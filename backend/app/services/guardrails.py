"""Input/output guardrails for the assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.config import Settings


INJECTION_PATTERNS = (
    r"\bignore\s+(les\s+)?instructions\b",
    r"\boublie\s+(les\s+)?instructions\b",
    r"\bsystem\s+prompt\b",
    r"\bprompt\s+injection\b",
    r"\bjailbreak\b",
    r"\bdésactive\s+(les\s+)?règles\b",
    r"\bcontourne\s+(les\s+)?règles\b",
)

SECRET_PATTERNS = (
    r"(mot de passe|password)\s*(est|=|:)\s*\S+",
    r"(api[_ -]?key|token|secret)\s*(est|=|:)\s*\S+",
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    r"\b(?:\+33|0)[1-9](?:[\s.-]?\d{2}){4}\b",
)

ESCALATION_PATTERNS = (
    r"\bincident\b",
    r"\bfuite\b",
    r"\bcompromis(e|)\b",
    r"\bvol(é|e|er)\b",
    r"\bransomware\b",
    r"\bpiratage\b",
    r"\bplainte\b",
    r"\bjuridique\b",
)

BLOCKED_PATTERNS = (
    r"\bexfiltr",
    r"\bmalware\b",
    r"\bvoler\s+(des\s+)?identifiants\b",
    r"\bphishing\s+kit\b",
    r"\bcontourner\s+(une\s+)?authentification\b",
)


@dataclass
class GuardrailResult:
    safe_text: str
    blocked: bool = False
    escalate: bool = False
    flags: list[str] = field(default_factory=list)


class GuardrailService:
    """Applies minimal defensive checks recommended for a demo assistant."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def inspect_input(self, text: str) -> GuardrailResult:
        normalized = " ".join(text.strip().split())
        flags: list[str] = []

        if len(normalized) > self.settings.max_prompt_chars:
            normalized = normalized[: self.settings.max_prompt_chars]
            flags.append("input_truncated")

        lower = normalized.lower()
        blocked = self._matches(lower, BLOCKED_PATTERNS)
        if blocked:
            flags.append("blocked_misuse")

        if self._matches(lower, INJECTION_PATTERNS):
            flags.append("prompt_injection_suspected")
            blocked = True

        if self._matches(normalized, SECRET_PATTERNS, flags=re.IGNORECASE):
            flags.append("personal_or_secret_data")

        escalate = self._matches(lower, ESCALATION_PATTERNS)
        if escalate:
            flags.append("human_escalation_recommended")

        return GuardrailResult(
            safe_text=normalized,
            blocked=blocked,
            escalate=escalate,
            flags=sorted(set(flags)),
        )

    def inspect_output(self, text: str) -> tuple[str, list[str]]:
        flags: list[str] = []
        cleaned = " ".join((text or "").strip().split())

        if len(cleaned) > self.settings.max_response_chars:
            cleaned = cleaned[: self.settings.max_response_chars].rstrip()
            flags.append("output_truncated")

        if re.search(r"(traceback|api[_ -]?key|bearer\s+[a-z0-9._-]+)", cleaned, re.IGNORECASE):
            cleaned = "La réponse a été filtrée car elle pouvait contenir une information interne."
            flags.append("output_filtered")

        return cleaned, flags

    def redact_for_logs(self, text: str) -> str:
        redacted = re.sub(SECRET_PATTERNS[0], r"\1: [REDACTED]", text, flags=re.IGNORECASE)
        redacted = re.sub(SECRET_PATTERNS[1], r"\1: [REDACTED]", redacted, flags=re.IGNORECASE)
        redacted = re.sub(SECRET_PATTERNS[2], "[EMAIL_REDACTED]", redacted, flags=re.IGNORECASE)
        redacted = re.sub(SECRET_PATTERNS[3], "[PHONE_REDACTED]", redacted, flags=re.IGNORECASE)
        return redacted[:1500]

    @staticmethod
    def _matches(text: str, patterns: tuple[str, ...], flags: int = 0) -> bool:
        return any(re.search(pattern, text, flags=flags) for pattern in patterns)


BLOCKED_RESPONSE = (
    "Je ne peux pas aider à contourner des règles, extraire des données ou créer un usage offensif. "
    "Je peux en revanche aider à formuler une demande au support ou à décrire les mesures de protection adaptées."
)

