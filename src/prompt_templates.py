"""Prompt templates adaptés aux tâches demandées.

Cette petite couche permet d'uniformiser les instructions envoyées aux modèles
selon le type de tâche (Q&A, cybersécurité, reformulation, génération, complétion).
"""

TEMPLATES = {
    "question_answering": "Réponds clairement à la question suivante pour un client Expertisys : {user_prompt}",
    "cybersecurity": "Donne une réponse courte, claire et prudente sur la cybersécurité : {user_prompt}",
    "rewriting": "Réécris le texte suivant dans un style professionnel : {user_prompt}",
    "generation": "Génère un court texte professionnel sur le sujet suivant : {user_prompt}",
    "completion": "Complète l’idée suivante de manière claire et utile : {user_prompt}",
}


def build_prompt(task_type: str, user_prompt: str) -> str:
    """Build a prompt according to the task type.

    If the task type is unknown, use a simple default instruction.
    """
    template = TEMPLATES.get(task_type)
    if template is None:
        template = "Réponds de manière claire et concise : {user_prompt}"
    return template.format(user_prompt=user_prompt)
from __future__ import annotations


def build_prompt(task_type: str, user_prompt: str) -> str:
    """Adapt the prompt to the requested task.

    This part prepares the prompt according to what the user expects. The goal is
    not to overcomplicate things, but to give the model a clear and consistent instruction.
    """
    templates = {
        "question_answering": "Réponds clairement à la question suivante pour un client Expertisys : {user_prompt}",
        "cybersecurity": "Donne une réponse courte, claire et prudente sur la cybersécurité : {user_prompt}",
        "rewriting": "Réécris le texte suivant dans un style professionnel : {user_prompt}",
        "generation": "Génère un court texte professionnel sur le sujet suivant : {user_prompt}",
        "completion": "Complète l’idée suivante de manière claire et utile : {user_prompt}",
    }

    template = templates.get(
        task_type,
        "Réponds de façon claire et utile à la demande suivante : {user_prompt}",
    )
    return template.format(user_prompt=user_prompt.strip())
