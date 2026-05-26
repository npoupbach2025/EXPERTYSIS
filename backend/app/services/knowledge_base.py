"""Small FAQ/knowledge-base retrieval service."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.schemas.chat import Source


TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9']+")
STOPWORDS = {
    "le",
    "la",
    "les",
    "un",
    "une",
    "des",
    "de",
    "du",
    "dans",
    "pour",
    "avec",
    "sur",
    "mon",
    "ma",
    "mes",
    "comment",
    "que",
    "quoi",
    "est",
    "il",
    "elle",
    "nous",
    "vous",
}


@dataclass(frozen=True)
class KnowledgeEntry:
    id: str
    title: str
    question: str
    answer: str
    keywords: tuple[str, ...]
    tags: tuple[str, ...]
    task: str


class KnowledgeBase:
    """Naive lexical retrieval, enough for a transparent academic prototype."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries = self._load_entries(path)

    def count(self) -> int:
        return len(self.entries)

    def all_sources(self) -> list[Source]:
        return [
            Source(id=entry.id, title=entry.title, answer=entry.answer, score=1.0, tags=list(entry.tags))
            for entry in self.entries
        ]

    def search(self, query: str, task: str | None = None, limit: int = 3) -> list[Source]:
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, KnowledgeEntry]] = []
        for entry in self.entries:
            text = f"{entry.question} {entry.title} {' '.join(entry.keywords)}"
            entry_tokens = self._tokens(text)
            overlap = len(query_tokens & entry_tokens)
            keyword_hits = sum(1 for keyword in entry.keywords if keyword.lower() in query.lower())
            task_bonus = 1 if task and task == entry.task else 0
            score = (overlap / max(1, len(query_tokens))) + (keyword_hits * 0.18) + (task_bonus * 0.12)
            if score > 0:
                scored.append((min(score, 1.0), entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            Source(id=entry.id, title=entry.title, answer=entry.answer, score=round(score, 3), tags=list(entry.tags))
            for score, entry in scored[:limit]
            if score >= 0.18
        ]

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {
            token.lower()
            for token in TOKEN_RE.findall(text)
            if len(token) > 2 and token.lower() not in STOPWORDS
        }

    @staticmethod
    def _load_entries(path: Path) -> list[KnowledgeEntry]:
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries: list[KnowledgeEntry] = []
        for item in raw:
            entries.append(
                KnowledgeEntry(
                    id=str(item["id"]),
                    title=str(item["title"]),
                    question=str(item["question"]),
                    answer=str(item["answer"]),
                    keywords=tuple(item.get("keywords", [])),
                    tags=tuple(item.get("tags", [])),
                    task=str(item.get("task", "question_answering")),
                )
            )
        return entries

