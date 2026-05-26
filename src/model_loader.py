from functools import lru_cache
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "distilgpt2": {
        "name": "distilgpt2",
        "type": "causal",
        "description": "Version allégée de GPT-2, rapide et simple à charger.",
        "advantages": ["léger", "rapide", "facile à tester"],
        "limits": ["moins fiable sur les consignes", "réponses parfois génériques"],
    },
    "gpt2": {
        "name": "gpt2",
        "type": "causal",
        "description": "Modèle classique de génération de texte avec un comportement simple à observer.",
        "advantages": ["génération fluide", "très connu", "simple à expliquer"],
        "limits": ["respect limité des instructions", "peut être verbeux ou hors sujet"],
    },
    "google/flan-t5-small": {
        "name": "google/flan-t5-small",
        "type": "seq2seq",
        "description": "Petit modèle instruction-tuned adapté aux tâches de consigne et de reformulation.",
        "advantages": ["bon pour les instructions", "léger", "adapté au question-réponse"],
        "limits": ["réponses courtes", "moins puissant qu'un grand modèle"],
    },
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "type": "causal",
        "description": "Petit modèle conversationnel inspiré des modèles de chat.",
        "advantages": ["dialogue naturel", "plus conversationnel", "intéressant pour les tests"],
        "limits": ["plus lourd", "peut être lent", "pas toujours disponible sur toutes les machines"],
    },
}


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=8)
def _load_model_from_hub(model_name: str):
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Modèle inconnu: {model_name}")

    config = MODEL_CONFIGS[model_name]
    model_type = config["type"]
    device = _get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Un modèle causal prédit la suite d'un texte, alors qu'un modèle seq2seq transforme
    # une entrée en sortie. Cette différence est importante pour construire la bonne logique.
    if model_type == "causal":
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype)

    model.to(device)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    return tokenizer, model, model_type


def load_model(model_name: str):
    """Load a tokenizer and a model, then return them with their generation type.

    Flan-T5 is especially useful here because it is instruction-tuned: it usually follows
    the prompt more naturally than a plain causal model like GPT-2.
    """
    try:
        return _load_model_from_hub(model_name)
    except Exception as exc:  # pragma: no cover - the user needs a graceful runtime fallback
        raise RuntimeError(f"Impossible de charger le modèle {model_name}: {exc}") from exc

