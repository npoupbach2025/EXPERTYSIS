"""Generation service for Expertisys."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.guardrails import BLOCKED_RESPONSE, GuardrailService
from app.services.knowledge_base import KnowledgeBase
from app.services.prompts import build_prompt


@dataclass
class LoadedSeq2SeqModel:
    tokenizer: Any
    model: Any
    torch: Any


class LLMService:
    """Lazy model wrapper with deterministic fallbacks for demos and tests."""

    def __init__(self, settings: Settings, guardrails: GuardrailService, knowledge: KnowledgeBase) -> None:
        self.settings = settings
        self.guardrails = guardrails
        self.knowledge = knowledge
        self._loaded: LoadedSeq2SeqModel | None = None
        self._load_error: str | None = None

    def generate(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        inspection = self.guardrails.inspect_input(request.message)
        sources = self.knowledge.search(inspection.safe_text, request.task) if request.use_knowledge_base else []

        if inspection.blocked:
            answer = BLOCKED_RESPONSE
            cleaned, output_flags = self.guardrails.inspect_output(answer)
            return ChatResponse(
                conversation_id=request.conversation_id or "",
                answer=cleaned,
                task=request.task,
                model="guardrails",
                grounded=False,
                escalate=True,
                safety_flags=sorted(set(inspection.flags + output_flags)),
                sources=[],
                response_time_ms=self._elapsed_ms(started),
            )

        if self._can_answer_from_knowledge(request.task, sources):
            answer = self._grounded_answer(sources[0].answer, inspection.escalate)
            cleaned, output_flags = self.guardrails.inspect_output(answer)
            return ChatResponse(
                conversation_id=request.conversation_id or "",
                answer=cleaned,
                task=request.task,
                model="faq",
                grounded=True,
                escalate=inspection.escalate,
                safety_flags=sorted(set(inspection.flags + output_flags)),
                sources=sources,
                response_time_ms=self._elapsed_ms(started),
            )

        context = "\n".join(f"- {source.title}: {source.answer}" for source in sources[:2])
        model_answer = self._generate_with_model(request, inspection.safe_text, context or None)
        if not model_answer:
            model_answer = self._fallback_answer(request.task, inspection.safe_text, request.style, bool(sources))

        cleaned, output_flags = self.guardrails.inspect_output(model_answer)
        if not self._looks_usable(cleaned):
            cleaned = self._fallback_answer(request.task, inspection.safe_text, request.style, bool(sources))
            cleaned, more_flags = self.guardrails.inspect_output(cleaned)
            output_flags.extend(more_flags)
            output_flags.append("fallback_used")

        return ChatResponse(
            conversation_id=request.conversation_id or "",
            answer=cleaned,
            task=request.task,
            model=self.settings.model_name if self._loaded else "fallback",
            grounded=bool(sources),
            escalate=inspection.escalate,
            safety_flags=sorted(set(inspection.flags + output_flags)),
            sources=sources,
            response_time_ms=self._elapsed_ms(started),
        )

    def model_status(self) -> dict[str, Any]:
        return {
            "name": self.settings.model_name,
            "enabled": self.settings.enable_model,
            "loaded": self._loaded is not None,
            "load_error": self._load_error,
        }

    def _generate_with_model(self, request: ChatRequest, message: str, context: str | None) -> str | None:
        if not self.settings.enable_model:
            return None

        loaded = self._get_model()
        if loaded is None:
            return None

        prompt = build_prompt(request.task, message, request.style, context=context)
        tokenizer = loaded.tokenizer
        model = loaded.model
        torch = loaded.torch

        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=140,
                    do_sample=False,
                    repetition_penalty=1.08,
                )
            return tokenizer.decode(output_ids[0], skip_special_tokens=True)
        except Exception as exc:  # pragma: no cover - runtime hardware/model dependent
            self._load_error = str(exc)
            return None

    def _get_model(self) -> LoadedSeq2SeqModel | None:
        if self._loaded is not None:
            return self._loaded
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.settings.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.settings.model_name)
            model.eval()
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
            self._loaded = LoadedSeq2SeqModel(tokenizer=tokenizer, model=model, torch=torch)
            return self._loaded
        except Exception as exc:  # pragma: no cover - model download/import dependent
            self._load_error = str(exc)
            return None

    @staticmethod
    def _can_answer_from_knowledge(task: str, sources: list[Any]) -> bool:
        return task in {"question_answering", "support", "cybersecurity"} and bool(sources) and sources[0].score >= 0.42

    @staticmethod
    def _grounded_answer(answer: str, escalate: bool) -> str:
        if not escalate:
            return answer
        return (
            f"{answer}\n\n"
            "Comme la demande peut être sensible, il est recommandé de transmettre le dossier à un conseiller Expertisys."
        )

    @staticmethod
    def _looks_usable(text: str) -> bool:
        if not text or len(text.split()) < 6:
            return False
        sample = f" {text.lower()} "
        french_signals = [" le ", " la ", " les ", " un ", " une ", " vous ", " votre ", " pour ", " est "]
        english_signals = [" the ", " and ", " your ", " with ", " user "]
        return sum(token in sample for token in french_signals) >= 1 and not any(token in sample for token in english_signals)

    @staticmethod
    def _fallback_answer(task: str, message: str, style: str, has_sources: bool) -> str:
        lowered = message.lower()
        if task == "cybersecurity" or "phishing" in lowered:
            return (
                "Vérifiez l'expéditeur, les liens et les pièces jointes avant toute action. "
                "Ne communiquez jamais vos identifiants depuis un lien reçu par email. "
                "En cas de doute, signalez le message au support Expertisys."
            )
        if task == "support" or any(term in lowered for term in ("connexion", "accès", "support", "mot de passe")):
            return (
                "Vérifiez d'abord vos identifiants, votre connexion et le navigateur utilisé. "
                "Si le problème persiste, contactez le support Expertisys avec le message d'erreur, l'heure du test et les étapes déjà réalisées."
            )
        if task == "rewriting":
            return f"Reformulation en style {style} : {message.strip().capitalize()}"
        if task == "generation":
            return (
                "Bonjour, votre demande a bien été prise en compte par Expertisys. "
                "Notre équipe va l'analyser et reviendra vers vous avec une réponse claire dans les meilleurs délais."
            )
        if task == "completion":
            return f"{message.strip()} appliquer des règles claires, limiter les accès inutiles et sensibiliser les utilisateurs."
        if has_sources:
            return "La base Expertisys contient des éléments proches, mais la demande nécessite une vérification humaine avant réponse définitive."
        return "Je peux répondre sur les FAQ, le support de premier niveau, la cybersécurité générale, la reformulation et la génération courte."

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return max(0, int((time.perf_counter() - started) * 1000))

