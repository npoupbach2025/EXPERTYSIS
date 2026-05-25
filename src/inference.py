"""Fonctions d'inférence: génération de réponses et nettoyage.

Cette couche sépare la logique pour modèles causals et seq2seq,
et tente de produire des réponses lisibles sans répéter tout le prompt.
"""

from .model_loader import load_model, MODEL_CONFIGS
from .prompt_templates import build_prompt
import torch
import time


def clean_response(response: str, prompt: str, max_len: int = 500) -> str:
    """Nettoie une réponse brute: supprime répétitions du prompt, espaces multiples, tronque si besoin."""
    if not response:
        return ""
    text = response.replace("\n", " ")
    # Supprimer le prompt si le modèle l'a répété
    if prompt and text.startswith(prompt):
        text = text[len(prompt):]
    # Collapse spaces
    text = " ".join(text.split())
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text.strip()


def generate_response(model_name: str, user_prompt: str, task_type: str, max_new_tokens: int = 120) -> (str, float):
    """Generate a response using the specified model. Returns (response_text, elapsed_seconds).

    If the model cannot be loaded or fails, a clear message is returned.
    """
    try:
        tokenizer, model, model_type, device = load_model(model_name)
    except Exception as e:
        return f"Le modèle n’a pas pu être chargé: {e}", 0.0

    prompt = build_prompt(task_type, user_prompt)

    try:
        start = time.time()
        model.eval()
        with torch.no_grad():
            if model_type == "seq2seq":
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
                text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                # causal models: encode the prompt and generate continuation
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        elapsed = time.time() - start
        cleaned = clean_response(text, prompt)
        if not cleaned:
            return "Le modèle n’a pas pu générer de réponse.", elapsed
        return cleaned, elapsed

    except Exception as e:
        return f"Le modèle n’a rencontré une erreur lors de la génération: {e}", 0.0
from __future__ import annotations

import re
from typing import Any

import torch

from .model_loader import load_model
from .prompt_templates import build_prompt

FAILURE_MESSAGE = "Le modèle n’a pas pu générer de réponse."


def clean_response(response: str, prompt: str) -> str:
    """Clean the model output so the interface stays readable."""
    if not response or not response.strip():
        return FAILURE_MESSAGE

    cleaned = response.replace(prompt, "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.replace("  ", " ").strip(" \n\t:-")

    # The answers should stay short for a classroom prototype, so we trim very long outputs.
    words = cleaned.split()
    if len(words) > 160:
        cleaned = " ".join(words[:160]).rstrip(" ,;:.!?") + "..."

    if not cleaned:
        return FAILURE_MESSAGE

    if cleaned.lower() in {prompt.lower(), "réponse", "response"}:
        return FAILURE_MESSAGE

    return cleaned


def _prepare_inputs(tokenizer: Any, text: str, model_type: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {key: value.to(device) for key, value in inputs.items()}


def generate_response(model_name: str, prompt: str, task_type: str, max_new_tokens: int = 120) -> str:
    """Generate an answer for the selected model.

    We separate causal and seq2seq models because they do not produce text in the same way.
    A causal model continues the input text, while a seq2seq model transforms an input into
    a direct output. That is why Flan-T5 is usually easier to steer for instructions.
    """
    if not prompt or not prompt.strip():
        return FAILURE_MESSAGE

    try:
        tokenizer, model, model_type = load_model(model_name)
        model_input = build_prompt(task_type, prompt)
        inputs = _prepare_inputs(tokenizer, model_input, model_type)
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            if model_type == "causal":
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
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

        return clean_response(decoded, model_input)
    except Exception:
        return FAILURE_MESSAGE
