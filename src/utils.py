"""Utilitaires simples pour la maquette Expertisys."""

from __future__ import annotations

from typing import List


def clean_response(text: str) -> str:
    """Supprimer les espaces inutiles et retourner un texte propre."""
    if not text:
        return ""
    return " ".join(text.strip().split())


def get_task_label(task_type: str) -> str:
    """Retourner un libellé lisible pour le type de tâche."""
    labels = {
        "question_answering": "Répondre à une question",
        "generation": "Générer du texte",
        "rewriting": "Réécrire avec un style donné",
        "completion": "Compléter une idée",
        "cybersecurity": "Conseils cybersécurité",
        "support": "Support client Expertisys",
    }
    return labels.get(task_type, "Tâche inconnue")


def get_example_prompts() -> List[str]:
    """Retourner les exemples cliquables affichés dans l'interface."""
    return [
        "Comment créer un mot de passe sécurisé ?",
        "Comment reconnaître un email de phishing ?",
        "Réécris ce message dans un style professionnel : j’ai un problème avec mon accès.",
        "Complète cette idée : pour améliorer la sécurité des postes utilisateurs, il faut...",
        "Génère un message court pour informer un client que sa demande est prise en charge.",
        "Comment contacter le support Expertisys ?",
    ]
