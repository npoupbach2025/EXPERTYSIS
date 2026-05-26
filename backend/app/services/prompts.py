"""Prompt templates aligned with the project report."""

from __future__ import annotations

from app.schemas.chat import StyleType, TaskType


TASK_LABELS: dict[str, str] = {
    "question_answering": "FAQ et question-réponse",
    "support": "Support client Expertisys",
    "cybersecurity": "Conseils cybersécurité",
    "rewriting": "Reformulation professionnelle",
    "generation": "Génération courte",
    "completion": "Complétion d'idée",
}

TASK_DESCRIPTIONS: dict[str, str] = {
    "question_answering": "Réponse claire à partir du message utilisateur et de la FAQ.",
    "support": "Préqualification et orientation vers le bon service.",
    "cybersecurity": "Bonnes pratiques courtes, prudentes et non alarmistes.",
    "rewriting": "Réécriture de messages dans un style choisi.",
    "generation": "Brouillon court et réutilisable.",
    "completion": "Aide à structurer une idée ou un ticket.",
}


def build_prompt(task: TaskType, message: str, style: StyleType, context: str | None = None) -> str:
    context_block = f"\nBase Expertisys utile:\n{context}\n" if context else ""

    templates = {
        "question_answering": (
            "Réponds clairement à la question suivante pour un client Expertisys. "
            "Si l'information manque, indique-le sans inventer."
        ),
        "support": (
            "Tu es l'assistant support Expertisys. Donne une réponse courte, professionnelle, "
            "puis indique quand contacter un humain si le cas est ambigu."
        ),
        "cybersecurity": (
            "Donne une réponse courte, prudente et opérationnelle sur la cybersécurité. "
            "N'invente pas de procédure interne inexistante."
        ),
        "rewriting": f"Réécris le texte suivant dans un style {style}, clair et poli.",
        "generation": "Génère un court texte professionnel et directement utilisable.",
        "completion": "Complète l'idée suivante de manière concise et utile pour un contexte d'entreprise.",
    }
    instruction = templates.get(task, templates["question_answering"])

    return (
        f"{instruction}\n"
        "Contraintes: répondre uniquement en français, rester concis, ne pas inventer de source, "
        "ne pas demander ni répéter de données sensibles."
        f"{context_block}\n"
        f"Demande utilisateur:\n{message}"
    )

