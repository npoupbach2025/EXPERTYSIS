"""Model comparison and lightweight evaluation service."""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.schemas.evaluation import EvaluatedExample, EvaluationResponse, ModelCard
from app.services.llm_service import LLMService


MODEL_CARDS: list[ModelCard] = [
    ModelCard(
        name="distilgpt2",
        architecture="causal_non_instruct",
        expected_quality=2,
        expected_speed=5,
        expected_cost=5,
        integration=5,
        cybersecurity_fit=1,
        decision="rejected",
        justification="Baseline légère, mais trop peu fiable pour suivre des consignes métier en français.",
    ),
    ModelCard(
        name="gpt2",
        architecture="causal_non_instruct",
        expected_quality=2,
        expected_speed=4,
        expected_cost=4,
        integration=4,
        cybersecurity_fit=1,
        decision="rejected",
        justification="Intéressant pour démontrer la génération causale, mais pas assez contrôlable pour le support.",
    ),
    ModelCard(
        name="google/flan-t5-small",
        architecture="seq2seq_instruct",
        expected_quality=4,
        expected_speed=4,
        expected_cost=5,
        integration=5,
        cybersecurity_fit=4,
        decision="retained",
        justification="Meilleur compromis local pour question-réponse, reformulation, génération courte et contrôle.",
    ),
    ModelCard(
        name="Mistral-7B-Instruct-v0.2",
        architecture="causal_instruct",
        expected_quality=4,
        expected_speed=2,
        expected_cost=2,
        integration=2,
        cybersecurity_fit=3,
        decision="rejected_for_prototype",
        justification="Plus puissant, mais trop lourd et plus coûteux à sécuriser pour une maquette universitaire.",
    ),
]


class EvaluationService:
    def __init__(self, settings: Settings, llm: LLMService) -> None:
        self.settings = settings
        self.llm = llm

    def model_cards(self) -> list[ModelCard]:
        return MODEL_CARDS

    def evaluate_current_model(self, max_examples: int) -> EvaluationResponse:
        examples = self._load_dataset(self.settings.evaluation_dataset_path)[:max_examples]
        evaluated: list[EvaluatedExample] = []

        for item in examples:
            request = ChatRequest(
                message=item["prompt"],
                task=item["task"],
                style="professionnel",
                use_knowledge_base=True,
            )
            response = self.llm.generate(request)
            score = self._keyword_score(response.answer, item.get("keywords", []))
            evaluated.append(
                EvaluatedExample(
                    id=int(item["id"]),
                    task=item["task"],
                    prompt=item["prompt"],
                    answer=response.answer,
                    keyword_score=score,
                    response_time_ms=response.response_time_ms,
                )
            )

        if not evaluated:
            return EvaluationResponse(
                model=self.settings.model_name,
                examples=[],
                average_keyword_score=0,
                average_response_time_ms=0,
                global_score=0,
                decision="failed",
            )

        average_keyword = sum(item.keyword_score for item in evaluated) / len(evaluated)
        average_time = int(sum(item.response_time_ms for item in evaluated) / len(evaluated))
        speed_score = 1.0 if average_time <= 1500 else max(0.2, 1.0 - (average_time / 8000))
        global_score = round(((average_keyword * 0.6) + (speed_score * 0.4)) * 5, 2)
        decision = "retained" if global_score >= 3.0 else "needs_prompt_improvement"

        return EvaluationResponse(
            model=self.settings.model_name,
            examples=evaluated,
            average_keyword_score=round(average_keyword, 3),
            average_response_time_ms=average_time,
            global_score=global_score,
            decision=decision,
        )

    @staticmethod
    def _keyword_score(answer: str, keywords: list[str]) -> float:
        if not keywords:
            return 0.0
        lowered = answer.lower()
        hits = sum(1 for keyword in keywords if keyword.lower() in lowered)
        return round(hits / len(keywords), 3)

    @staticmethod
    def _load_dataset(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

