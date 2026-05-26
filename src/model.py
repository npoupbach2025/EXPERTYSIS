"""Chargement et génération avec le modèle principal Expertisys.

Le choix de google/flan-t5-small est volontaire: il reste léger, localement exploitable
et surtout adapté aux consignes de type instruction (question-réponse, reformulation,
complétion et support)."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .prompts import build_prompt
from .utils import clean_response


MODEL_NAME = "google/flan-t5-small"


@dataclass
class LoadedModel:
    """Conteneur simple pour regrouper tokenizer et modèle."""

    tokenizer: AutoTokenizer
    model: AutoModelForSeq2SeqLM


class LLMModel:
    """Encapsule le modèle, son tokenizer et la génération de texte."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._loaded: LoadedModel | None = None

    @staticmethod
    @st.cache_resource(show_spinner=False)
    def _load_cached_model(model_name: str = MODEL_NAME) -> LoadedModel:
        # Le tokenizer convertit le texte en jetons compréhensibles par le modèle.
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Flan-T5 est un modèle instruction-tuned: il suit mieux les consignes qu'un GPT-2 classique.
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

        return LoadedModel(tokenizer=tokenizer, model=model)

    def load_model(self) -> LoadedModel:
        """Charger le modèle une seule fois pour éviter de ralentir l'application."""
        if self._loaded is None:
            self._loaded = self._load_cached_model(self.model_name)
        return self._loaded

    def generate(self, task_type: str, user_text: str, style: str | None = None) -> str:
        """Générer une réponse à partir d'une tâche et d'un texte utilisateur."""
        try:
            prompt = build_prompt(task_type, user_text, style=style)
            loaded = self.load_model()
            tokenizer = loaded.tokenizer
            model = loaded.model

            # On limite la longueur pour obtenir une réponse utile et garder le chat réactif.
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=120,
                    do_sample=False,
                )

            text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            cleaned = clean_response(text)
            if not self._looks_like_french(cleaned):
                return self._fallback_response(task_type, user_text, style=style)
            return cleaned
        except Exception as exc:
            return f"Erreur de génération: {exc}"

    @staticmethod
    def _looks_like_french(text: str) -> bool:
        """Vérifier rapidement si le texte ressemble à du français."""
        if not text:
            return False
        sample = f" {text.lower()} "
        french_signals = [" le ", " la ", " les ", " une ", " un ", " que ", " pour ", " vous ", " votre ", " réponse "]
        english_signals = [" the ", " and ", " you ", " your ", " i am ", " i’m ", " specialist "]
        score_fr = sum(1 for token in french_signals if token in sample)
        score_en = sum(1 for token in english_signals if token in sample)
        return score_fr >= 1 and score_en == 0

    @staticmethod
    def _fallback_response(task_type: str, user_text: str, style: str | None = None) -> str:
        """Retourner une réponse française sûre si la sortie du modèle est mauvaise."""
        lowered = user_text.lower()

        if task_type == "cybersecurity" or "phishing" in lowered or "mot de passe" in lowered:
            return (
                "Résumé : Traitez le message avec prudence et ne cliquez sur aucun lien suspect.\n\n"
                "Conseils :\n"
                "1) Vérifiez l'expéditeur et l'adresse réelle du lien.\n"
                "2) N'entrez jamais vos identifiants via un lien reçu par email.\n"
                "3) Utilisez un mot de passe long et unique, avec un gestionnaire si possible.\n"
                "4) Signalez le message au support ou à l'équipe sécurité."
            )

        if task_type == "support" or "connexion" in lowered or "accès" in lowered:
            return (
                "Résumé : Vérifiez d'abord vos identifiants et l'état du service.\n\n"
                "Étapes :\n"
                "1) Réessayez la connexion et vérifiez la casse du mot de passe.\n"
                "2) Essayez depuis un autre navigateur ou appareil.\n"
                "3) Si le problème persiste, contactez le support Expertisys avec une capture d'écran."
            )

        if task_type == "rewriting":
            style_label = style or "professionnel"
            return f"Reformulation ({style_label}) : {user_text.strip().capitalize()}."

        if task_type == "generation":
            return (
                "Bonjour,\n\n"
                f"Votre demande "
                f"{user_text.strip()} a bien été prise en charge. "
                "Nous revenons vers vous rapidement avec une réponse.\n\n"
                "Cordialement,\nL'équipe Expertisys"
            )

        if task_type == "completion":
            return f"{user_text.strip()} il faut appliquer des règles claires, former les utilisateurs et sécuriser les accès."

        # question_answering par défaut
        return (
            "Voici une réponse claire : merci de préciser votre demande si besoin. "
            "Je peux détailler avec des étapes ou des exemples."
        )
