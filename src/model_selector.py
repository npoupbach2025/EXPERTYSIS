from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import load_json

DEFAULT_MODEL = "google/flan-t5-small"


def get_model_justification(model_name: str) -> str:
    """Explain why a model is retained or not in the Expertisys prototype."""
    justifications = {
        "distilgpt2": "Rapide et léger, mais ses réponses restent souvent génériques et peu adaptées aux consignes métier.",
        "gpt2": "Capable de générer du texte, mais moins fiable pour un support client structuré et des réponses orientées tâche.",
        "google/flan-t5-small": "Bon compromis entre qualité, rapidité, coût et simplicité d’intégration pour des consignes courtes.",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "Intéressant pour le dialogue, mais plus lourd et parfois plus lent selon la machine disponible.",
    }
    return justifications.get(model_name, "Modèle évalué dans le prototype Expertisys.")


def choose_best_model(results_path: str | Path) -> tuple[str, str]:
    """Read the comparison file, ignore failed models, and select the best one."""
    results = load_json(results_path)
    if not isinstance(results, dict) or not results.get("models"):
        return DEFAULT_MODEL, get_model_justification(DEFAULT_MODEL)

    best_model = None
    best_score = -1.0
    best_justification = get_model_justification(DEFAULT_MODEL)

    for model_result in results.get("models", []):
        if not isinstance(model_result, dict):
            continue
        if model_result.get("status") == "failed":
            continue

        score = float(model_result.get("global_score", 0) or 0)
        model_name = model_result.get("name", DEFAULT_MODEL)
        if score > best_score:
            best_score = score
            best_model = model_name
            best_justification = model_result.get("justification") or get_model_justification(model_name)

    if best_model is None:
        return DEFAULT_MODEL, get_model_justification(DEFAULT_MODEL)

    return best_model, best_justification
