"""Construction des prompts pour les différentes tâches Expertisys.

Cette couche adapte le texte envoyé au LLM selon l'intention de l'utilisateur.
"""

from __future__ import annotations


STYLE_LABELS = {
    "professionnel": "professionnel",
    "simple": "simple",
    "synthétique": "synthétique",
    "amical": "amical",
    "formel": "formel",
}


def build_prompt(task_type: str, user_text: str, style: str | None = None) -> str:
    """Construire un prompt adapté à la tâche demandée par l'utilisateur."""
    text = user_text.strip()
    selected_style = STYLE_LABELS.get((style or "professionnel").lower(), "professionnel")

    templates = {
        "question_answering": "Réponds uniquement en français, clairement et précisément, à la question suivante : {user_text}",
        "generation": "Réponds uniquement en français et génère un court texte professionnel sur le sujet suivant : {user_text}",
        "rewriting": "Réponds uniquement en français et réécris le texte suivant dans un style {style} : {user_text}",
        "completion": "Réponds uniquement en français et complète l’idée suivante de manière claire et utile : {user_text}",
        "cybersecurity": "Réponds uniquement en français, de manière courte, claire et prudente, sur la cybersécurité : {user_text}",
        "support": "Tu es l’assistant support d’Expertisys. Réponds uniquement en français et clairement au client : {user_text}",
    }

    template = templates.get(
        task_type,
        "Réponds uniquement en français, de manière claire, utile et professionnelle à la demande suivante : {user_text}",
    )
    return template.format(user_text=text, style=selected_style)
