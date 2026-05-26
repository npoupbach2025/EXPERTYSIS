"""Prompt templates adaptés aux tâches demandées.

Cette couche prépare une instruction claire envoyée aux modèles en fonction
du type de tâche demandé par l'utilisateur.
"""

TEMPLATES = {
    "question_answering": "Réponds uniquement en français, de manière professionnelle et précise. Structure ta réponse : 1) Bref résumé 2) Étapes claires 3) Conseils pratiques. Question : {user_prompt}",
    "cybersecurity": "Réponds uniquement en français, de manière concise et prudente, en privilégiant la sécurité et les bonnes pratiques. Structure : (résumé / risques / actions recommandées). Demande : {user_prompt}",
    "rewriting": "Réécris uniquement en français dans un style professionnel, clair et concis : {user_prompt}",
    "generation": "Génère uniquement en français un court texte professionnel et bien structuré sur : {user_prompt}",
    "completion": "Complète uniquement en français l’idée suivante de manière claire, utile et actionnable : {user_prompt}",
    "rgpd": "Réponds uniquement en français en donnant des conseils conformes au RGPD et bonnes pratiques de protection des données : {user_prompt}",
    "support_tech": "Réponds uniquement en français, fournis des étapes de diagnostic claires, les informations à collecter et les actions à effectuer pour le support technique : {user_prompt}",
}


def build_prompt(task_type: str, user_prompt: str) -> str:
    """Return a formatted prompt for the given task type.

    If the task type is unknown, a generic fallback instruction is used.
    """
    default = "Réponds uniquement en français, de manière claire et utile : {user_prompt}"
    template = TEMPLATES.get(task_type, default)
    return template.format(user_prompt=user_prompt.strip())
