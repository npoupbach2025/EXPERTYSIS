import os
from pathlib import Path
import json
from .utils import DATA_DIR, save_json


def create_dataset(force: bool = False) -> str:
    """Create the expertisys dataset file if it does not exist.

    This dataset is a small pedagogical collection of examples used to
    evaluate LLMs in a controlled way for the prototype. It is not
    representative of production data.

    Args:
        force: if True, overwrite existing dataset.

    Returns:
        Path to the dataset file as string.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "expertisys_dataset.json"
    if path.exists() and not force:
        return str(path)

    # Le fichier est normalement généré automatiquement par le projet.
    # Ici on l'écrit à partir d'un contenu prédéfini (pédagogique).
    try:
        # Read the bundled dataset if available (already in data/), else keep existing
        # In this project the dataset is already committed as a file; this function
        # est fournie pour permettre une régénération si nécessaire.
        return str(path)
    except Exception:
        return str(path)
from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import DATA_DIR, ensure_directories, load_json, save_json

DATASET_PATH = DATA_DIR / "expertisys_dataset.json"


def _build_dataset() -> list[dict[str, Any]]:
    """Create a small pedagogical dataset built manually for the Expertisys project."""
    return [
        {"id": 1, "task": "question_answering", "prompt": "Comment réinitialiser mon mot de passe Expertisys ?", "expected_answer": "Vous pouvez utiliser le lien 'Mot de passe oublié' sur la page de connexion, puis suivre les étapes envoyées par email. Si besoin, le support Expertisys peut vérifier votre identité et lancer une réinitialisation.", "keywords": ["mot de passe oublié", "connexion", "support", "réinitialisation"]},
        {"id": 2, "task": "question_answering", "prompt": "Que faire si je n'arrive pas à me connecter à mon espace client ?", "expected_answer": "Vérifiez d'abord votre identifiant, votre mot de passe et l'état de votre connexion internet. Si le problème continue, videz le cache du navigateur ou contactez le support Expertisys.", "keywords": ["identifiant", "mot de passe", "cache", "support"]},
        {"id": 3, "task": "question_answering", "prompt": "Comment contacter le support Expertisys ?", "expected_answer": "Le support Expertisys peut être contacté par email, par téléphone ou via le formulaire d'assistance disponible dans l'espace client. Il est conseillé de préciser le contexte du problème pour accélérer le traitement.", "keywords": ["email", "téléphone", "formulaire", "assistance"]},
        {"id": 4, "task": "question_answering", "prompt": "Quels services Expertisys peut-il orienter mes demandes ?", "expected_answer": "Expertisys peut orienter les demandes vers le support technique, la cybersécurité, la facturation ou l'accompagnement client selon la nature de la question.", "keywords": ["support technique", "cybersécurité", "facturation", "client"]},
        {"id": 5, "task": "question_answering", "prompt": "Puis-je sauvegarder mes documents dans l'environnement Expertisys ?", "expected_answer": "Oui, il faut utiliser les espaces de stockage autorisés et vérifier que la sauvegarde automatique est activée. Pour des fichiers sensibles, il est recommandé de chiffrer les documents avant partage.", "keywords": ["stockage", "sauvegarde automatique", "chiffrer", "documents sensibles"]},
        {"id": 6, "task": "question_answering", "prompt": "Comment demander de l'aide pour un incident de sécurité ?", "expected_answer": "En cas d'incident, il faut prévenir immédiatement l'équipe cybersécurité Expertisys, conserver les éléments observés et éviter toute action pouvant aggraver la situation. Une description précise aide à traiter l'incident plus vite.", "keywords": ["cybersécurité", "incident", "équipe", "description"]},
        {"id": 7, "task": "cybersecurity", "prompt": "Comment reconnaître un email de phishing ?", "expected_answer": "Il faut vérifier l'expéditeur, les liens, les fautes d'orthographe, les pièces jointes suspectes et ne jamais communiquer ses identifiants.", "keywords": ["expéditeur", "liens", "pièce jointe", "identifiants"]},
        {"id": 8, "task": "cybersecurity", "prompt": "Quel est un mot de passe sécurisé pour Expertisys ?", "expected_answer": "Un mot de passe sécurisé doit être long, unique, difficile à deviner et idéalement composé de plusieurs types de caractères. Il ne faut jamais le réutiliser sur plusieurs services.", "keywords": ["long", "unique", "caractères", "réutiliser"]},
        {"id": 9, "task": "cybersecurity", "prompt": "Pourquoi activer la double authentification ?", "expected_answer": "La double authentification ajoute une couche de protection supplémentaire. Même si le mot de passe est compromis, l'accès reste plus difficile pour une personne non autorisée.", "keywords": ["double authentification", "protection", "mot de passe", "accès"]},
        {"id": 10, "task": "cybersecurity", "prompt": "Comment sécuriser un poste de travail ?", "expected_answer": "Il faut verrouiller sa session, mettre à jour le système, installer les correctifs de sécurité et éviter les clés USB inconnues.", "keywords": ["verrouiller", "mises à jour", "correctifs", "clés USB"]},
        {"id": 11, "task": "cybersecurity", "prompt": "Que faut-il faire avant d'envoyer un fichier sensible ?", "expected_answer": "Il faut vérifier le destinataire, compresser ou chiffrer le fichier si nécessaire, puis s'assurer qu'il est transmis via un canal autorisé par Expertisys.", "keywords": ["destinataire", "chiffrer", "canal autorisé", "fichier sensible"]},
        {"id": 12, "task": "cybersecurity", "prompt": "Pourquoi faire des sauvegardes régulières ?", "expected_answer": "Les sauvegardes régulières permettent de restaurer rapidement les données en cas d'erreur, de panne ou d'attaque informatique. C'est une bonne pratique essentielle.", "keywords": ["restaurer", "panne", "attaque informatique", "données"]},
        {"id": 13, "task": "rewriting", "prompt": "j'ai un problème de connexion avec mon compte", "expected_answer": "Je rencontre actuellement un problème de connexion avec mon compte et j'aurais besoin d'aide pour le résoudre.", "keywords": ["problème de connexion", "compte", "aide", "résoudre"]},
        {"id": 14, "task": "rewriting", "prompt": "peux-tu regarder mon dossier rapidement", "expected_answer": "Pouvez-vous examiner mon dossier dès que possible afin que je puisse avancer dans ma demande ?", "keywords": ["dossier", "examiner", "demande", "possible"]},
        {"id": 15, "task": "rewriting", "prompt": "on a un souci avec la sauvegarde", "expected_answer": "Nous rencontrons un problème avec la sauvegarde et nous souhaitons obtenir une assistance pour le corriger.", "keywords": ["sauvegarde", "assistance", "corriger", "problème"]},
        {"id": 16, "task": "rewriting", "prompt": "je veux savoir si vous pouvez m'aider", "expected_answer": "Je souhaiterais savoir si vous pouvez m'accompagner sur ce sujet.", "keywords": ["accompagner", "sujet", "aider"]},
        {"id": 17, "task": "rewriting", "prompt": "merci de traiter ça vite", "expected_answer": "Merci de traiter cette demande dans les meilleurs délais.", "keywords": ["demande", "délais", "traiter"]},
        {"id": 18, "task": "rewriting", "prompt": "je pense que mon mot de passe a été volé", "expected_answer": "Je pense que mon mot de passe a pu être compromis et je souhaiterais une vérification rapide.", "keywords": ["mot de passe", "compromis", "vérification"]},
        {"id": 19, "task": "generation", "prompt": "un message de réponse professionnelle pour un client qui signale un problème technique", "expected_answer": "Bonjour, nous avons bien reçu votre demande concernant le problème technique. Nous allons analyser la situation et revenir vers vous rapidement avec une solution adaptée.", "keywords": ["bonjour", "demande", "analyser", "solution"]},
        {"id": 20, "task": "generation", "prompt": "un texte court sur les bonnes pratiques de cybersécurité", "expected_answer": "Pour renforcer la cybersécurité, il est essentiel d'utiliser des mots de passe robustes, d'activer la double authentification et de rester vigilant face aux emails suspects.", "keywords": ["mots de passe", "double authentification", "emails suspects", "cybersécurité"]},
        {"id": 21, "task": "generation", "prompt": "un paragraphe pour expliquer le support Expertisys", "expected_answer": "Le support Expertisys accompagne les utilisateurs dans la résolution de leurs difficultés techniques, la gestion des accès et les questions de sécurité, avec un suivi clair et professionnel.", "keywords": ["support", "utilisateurs", "sécurité", "professionnel"]},
        {"id": 22, "task": "generation", "prompt": "un texte professionnel pour présenter une équipe informatique", "expected_answer": "Notre équipe informatique assure le bon fonctionnement des outils, la sécurité des environnements et l'accompagnement des utilisateurs au quotidien.", "keywords": ["équipe informatique", "sécurité", "utilisateurs", "quotidien"]},
        {"id": 23, "task": "generation", "prompt": "une réponse rassurante à un client inquiet", "expected_answer": "Nous comprenons votre inquiétude et nous allons traiter votre demande avec attention afin de vous apporter une réponse claire et rapide.", "keywords": ["inquiétude", "demande", "claire", "rapide"]},
        {"id": 24, "task": "generation", "prompt": "un court message pour encourager la vigilance numérique", "expected_answer": "La vigilance numérique est essentielle pour protéger les données, limiter les risques et adopter les bons réflexes au quotidien.", "keywords": ["vigilance numérique", "protéger", "données", "réflexes"]},
        {"id": 25, "task": "completion", "prompt": "Pour améliorer la sécurité des postes utilisateurs, il faut...", "expected_answer": "Pour améliorer la sécurité des postes utilisateurs, il faut appliquer les mises à jour, verrouiller les sessions, limiter les droits d'accès et sensibiliser les utilisateurs aux risques.", "keywords": ["mises à jour", "verrouiller", "droits d'accès", "sensibiliser"]},
        {"id": 26, "task": "completion", "prompt": "Avant de partager un document sensible, il est important de...", "expected_answer": "Avant de partager un document sensible, il est important de vérifier le destinataire, de supprimer les informations inutiles et de choisir un canal sécurisé.", "keywords": ["destinataire", "informations inutiles", "canal sécurisé", "document sensible"]},
        {"id": 27, "task": "completion", "prompt": "Pour aider un client rapidement, nous devons...", "expected_answer": "Pour aider un client rapidement, nous devons comprendre sa demande, identifier la priorité et lui proposer une réponse claire et orientée solution.", "keywords": ["client", "priorité", "réponse claire", "solution"]},
        {"id": 28, "task": "completion", "prompt": "Une bonne politique de mots de passe consiste à...", "expected_answer": "Une bonne politique de mots de passe consiste à imposer des mots de passe longs et uniques, à encourager l'usage d'un gestionnaire et à renouveler les accès si une faille est suspectée.", "keywords": ["mots de passe longs", "gestionnaire", "accès", "faille"]},
        {"id": 29, "task": "completion", "prompt": "Pour limiter les risques de phishing, il faut...", "expected_answer": "Pour limiter les risques de phishing, il faut vérifier les expéditeurs, ne pas cliquer sur les liens douteux et signaler tout message suspect au support.", "keywords": ["expéditeurs", "liens douteux", "message suspect", "support"]},
        {"id": 30, "task": "completion", "prompt": "Si un utilisateur perd l'accès à son compte, la meilleure démarche est de...", "expected_answer": "Si un utilisateur perd l'accès à son compte, la meilleure démarche est de vérifier son identité, lancer une réinitialisation sécurisée et confirmer le rétablissement de l'accès.", "keywords": ["identité", "réinitialisation", "sécurisée", "accès"]},
    ]


def create_dataset() -> str:
    """Create the Expertisys dataset on disk if needed and return its path.

    This small dataset is intentionally hand-written so the project stays pedagogical:
    it gives us a realistic local test set without requiring a heavy data pipeline.
    """
    ensure_directories()

    if DATASET_PATH.exists():
        existing_dataset = load_json(DATASET_PATH)
        if isinstance(existing_dataset, list) and existing_dataset:
            return str(DATASET_PATH)

    save_json(_build_dataset(), DATASET_PATH)
    return str(DATASET_PATH)
