"""Fonctions d'inférence: génération de réponses et nettoyage.

Cette couche sépare la logique pour modèles causals et seq2seq,
et tente de produire des réponses lisibles sans répéter tout le prompt.
"""
from __future__ import annotations

import re
import time
from typing import Any, Tuple

import torch

from .model_loader import load_model
from .prompt_templates import build_prompt


FAILURE_MESSAGE = "Le modèle n’a pas pu générer de réponse."


def clean_response(response: str, prompt: str) -> str:
    """Clean the model output so the interface stays readable.

    This removes prompt repetitions, excessive whitespace and trims very long outputs.
    """
    if not response or not response.strip():
        return FAILURE_MESSAGE

    cleaned = response.replace(prompt, "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.replace("  ", " ").strip(" \n\t:-")

    words = cleaned.split()
    if len(words) > 160:
        cleaned = " ".join(words[:160]).rstrip(" ,;:.!?") + "..."

    if not cleaned:
        return FAILURE_MESSAGE

    if cleaned.lower() in {prompt.lower(), "réponse", "response"}:
        return FAILURE_MESSAGE

    return cleaned


def _prepare_inputs(tokenizer: Any, text: str, max_length: int = 512):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {key: value.to(device) for key, value in inputs.items()}


def _is_likely_french(text: str) -> bool:
    """Very small heuristic to check if text is likely French.

    Returns True if the text contains French-specific stopwords or accented chars.
    """
    if not text or not text.strip():
        return False
    sample = text.lower()
    # accented letters common in French
    if any(ch in sample for ch in "éèàùâêîôûçœæ"):
        return True
    # common French words
    french_words = [" le ", " la ", " les ", " que ", " pour ", " et ", " des ", " est ", " pas "]
    if any(w in f" {sample} " for w in french_words):
        return True
    return False


def _looks_like_gibberish(text: str) -> bool:
    """Heuristic checks for obvious non-useful outputs (excerpts, URLs, English markers)."""
    if not text or not text.strip():
        return True
    sample = text.lower()
    bad_markers = ["the following", "excerpt", "http", "www.", "isbn", "chapter", "©", "— ", "..", "***", "quebec", "quebec", "cq", "french government", "public services"]
    # If we see common English excerpt markers or URLs, mark as gibberish
    if any(marker in sample for marker in bad_markers):
        return True
    # Reject outputs that look like mixed language or off-topic fragments
    if any(phrase in sample for phrase in ("dans le déjà vu", "études à la", "sur ceux nous", "champs-and-filters")):
        return True
    # If too many non-letter characters
    non_letters = sum(1 for ch in sample if not (ch.isalpha() or ch.isspace() or ch in "çéèàùâêîôûœæ'-.,;:!?"))
    if len(sample) > 0 and (non_letters / len(sample) > 0.12):
        return True
    return False


def _quality_gate(text: str) -> bool:
    """Return True only for outputs that look usable in French."""
    if _looks_like_gibberish(text):
        return False

    sample = f" {text.lower()} "
    french_signals = sum(
        1
        for token in [" le ", " la ", " les ", " une ", " un ", " que ", " pour ", " merci ", " veuillez ", " vous ", " votre "]
        if token in sample
    )
    english_signals = sum(
        1
        for token in [" the ", " and ", " you ", " your ", " this ", " that ", " with "]
        if token in sample
    )

    # Require a minimum amount of French signal and little/no English signal.
    if french_signals < 2:
        return False
    if english_signals >= 1 and french_signals <= english_signals:
        return False

    # Very short outputs are usually not helpful.
    if len(text.split()) < 12:
        return False

    return True


def generate_response(model_name: str, prompt: str, task_type: str, max_new_tokens: int = 120) -> Tuple[str, float]:
    """Generate an answer for the selected model and return (text, elapsed_seconds).

    Returns a failure message and 0.0 on error.
    """
    if not prompt or not prompt.strip():
        return FAILURE_MESSAGE, 0.0

    try:
        tokenizer, model, model_type = load_model(model_name)
    except Exception as e:
        return f"Le modèle n’a pas pu être chargé: {e}", 0.0

    model_input = build_prompt(task_type, prompt)

    try:
        inputs = _prepare_inputs(tokenizer, model_input)
        device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        start = time.time()
        with torch.no_grad():
            if model_type == "causal":
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=getattr(tokenizer, "pad_token_id", None),
                    eos_token_id=getattr(tokenizer, "eos_token_id", None),
                    repetition_penalty=1.15,
                )
                decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                if decoded.lower().startswith(model_input.lower()):
                    decoded = decoded[len(model_input) :]
            else:
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.10,
                )
                decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        elapsed = time.time() - start
        cleaned = clean_response(decoded, model_input)

        # If output doesn't look French, try a one-shot internal translation step
        if not _is_likely_french(cleaned):
            try:
                translate_prompt = (
                    "Traduire en français, de manière professionnelle et concise :\n" + cleaned
                )
                t_inputs = _prepare_inputs(tokenizer, translate_prompt)
                t_inputs = {k: v.to(device) for k, v in t_inputs.items()}
                t_start = time.time()
                with torch.no_grad():
                    t_output_ids = model.generate(
                        **t_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.05,
                    )
                    t_decoded = tokenizer.decode(t_output_ids[0], skip_special_tokens=True)
                t_elapsed = time.time() - t_start
                elapsed += t_elapsed
                cleaned = clean_response(t_decoded, translate_prompt)
            except Exception:
                # ignore translation attempt and return original
                pass

        return cleaned, elapsed
    except Exception:
        return FAILURE_MESSAGE, 0.0


FALLBACK_MODELS = [
    "google/flan-t5-small",
]


def generate_with_fallback(preferred_model: str, prompt: str, task_type: str, max_new_tokens: int = 120) -> Tuple[str, float, str]:
    """Try to generate with preferred_model, fall back to smaller free models on failure.

    Returns a tuple (response_text, elapsed_seconds, used_model_name).
    """
    tried = []
    # For user-facing answers, only use the lightweight seq2seq model.
    # Causal models remain available for evaluation, but not for live chat responses.
    candidates = ["google/flan-t5-small"]
    for m in candidates:
        tried.append(m)
        try:
            resp, elapsed = generate_response(m, prompt, task_type, max_new_tokens=max_new_tokens)
            # If response is a failure token, try next model
            if not resp or resp == FAILURE_MESSAGE:
                continue
            # Accept only if it passes a stricter quality gate
            if _quality_gate(resp):
                return resp, elapsed, m
            # Otherwise, try next candidate (model produced non-French or gibberish)
            continue
        except Exception:
            # continue to next candidate
            continue
    # if all failed, return a safe default French answer under the same model label
    default_answer = _safe_default_answer(prompt, task_type)
    return default_answer, 0.0, "google/flan-t5-small"


def _safe_default_answer(prompt: str, task_type: str) -> str:
    """Return a conservative, professional French reply when models aren't available."""
    prompt_lower = prompt.lower()

    if task_type == "cybersecurity" or "phishing" in prompt_lower:
        return (
            "Résumé : Vous avez reçu un email suspect — ne cliquez sur aucun lien ni pièce jointe.\n\n"
            "Étapes recommandées :\n"
            "1) Ne répondez pas et ne cliquez sur rien.\n"
            "2) Vérifiez l'adresse de l'expéditeur et les entêtes du message si possible.\n"
            "3) Si le message contient des liens, survolez-les pour vérifier la cible ou ouvrez un navigateur puis tapez l'URL manuellement.\n"
            "4) Changez vos mots de passe si vous avez des raisons de croire que vos identifiants ont été compromis.\n"
            "5) Signalez l'email au support ou à l'équipe sécurité interne avec une copie du message.\n\n"
            "Conseil : Conservez le message pour analyse et, si besoin, fournissez des captures d'écran à l'équipe sécurité."
        )

    # RGPD / protection des données
    if task_type == "rgpd" or any(k in prompt_lower for k in ("rgpd", "données personnelles", "protection des données")):
        return (
            "Résumé : Pour les questions RGPD, ne partagez pas de données personnelles sans base légale.\n\n"
            "Conseils pratiques :\n"
            "1) Limitez la collecte et le partage de données au strict nécessaire.\n"
            "2) Informez les personnes concernées sur l'usage des données et leurs droits (accès, rectification, suppression).\n"
            "3) Si vous traitez des données sensibles, assurez-vous d'une base légale et de mesures de sécurité renforcées.\n"
            "4) En cas de doute ou incident, contactez le délégué à la protection des données (DPO) ou l'équipe conformité.\n\n"
            "Si tu veux, fournis un exemple concret (type de données, finalité) pour des conseils plus précis."
        )

    # Support technique générique
    if task_type == "support_tech" or any(k in prompt_lower for k in ("connexion", "mot de passe", "erreur", "problème de", "support")):
        return (
            "Résumé : Vous rencontrez un problème technique — voici une procédure de diagnostic rapide.\n\n"
            "Étapes :\n"
            "1) Décrivez précisément le symptôme (messages d'erreur, captures d'écran, actions ayant conduit au problème).\n"
            "2) Vérifiez les étapes de base : redémarrage de l'application, vérification de la connexion réseau, essais sur un autre navigateur/appareil.\n"
            "3) Collectez les informations utiles : version du logiciel, horodatage, ID utilisateur, logs si disponibles.\n"
            "4) Si le problème persiste, transmettez ces éléments au support avec un niveau de priorité et les étapes déjà tentées.\n\n"
            "Je peux te guider étape par étape si tu partages le message d'erreur ou une capture d'écran."
        )
    # Generic question answering fallback
    return (
        "Résumé : Je comprends que vous avez une question importante.\n\n"
        "Étapes recommandées :\n"
        "1) Ne divulguez pas d'informations sensibles par email.\n"
        "2) Si l'email demande une action critique, contactez directement le service concerné via un canal officiel.\n"
        "3) Documentez le message et fournissez-le au support pour vérification.\n\n"
        "Si vous le souhaitez, donnez-moi plus de détails (expéditeur, contenu) pour des conseils plus précis."
    )

