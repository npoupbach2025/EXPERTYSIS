"""Utilitaires simples pour la maquette Expertisys."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def ensure_directories() -> None:
    """Créer les dossiers de données et de résultats si nécessaire."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path):
    """Lire un fichier JSON et retourner None s'il est absent."""
    json_path = Path(path)
    if not json_path.exists():
        return None
    return json.loads(json_path.read_text(encoding="utf-8"))


def save_json(data, path: str | Path) -> None:
    """Écrire un fichier JSON UTF-8 indenté."""
    json_path = Path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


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
