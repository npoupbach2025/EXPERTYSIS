"""Vérification rapide du projet Expertisys.

Le script ne charge pas Hugging Face par défaut : il valide les imports, le dataset
local et la nouvelle couche FastAPI avec le mode fallback.
"""
import os
import json
import sys
from pathlib import Path

from src.utils import ensure_directories, DATA_DIR
from src.utils import clean_response
from src.dataset_builder import create_dataset
from src.prompt_templates import build_prompt


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
os.environ.setdefault("EXPERTYSIS_ENABLE_MODEL", "false")


def main():
    print("Vérification des dossiers...")
    ensure_directories()
    print(f"DATA_DIR: {DATA_DIR}")

    # Dataset
    ds_path = Path(DATA_DIR) / "expertisys_dataset.json"
    if ds_path.exists():
        data = json.loads(ds_path.read_text(encoding='utf-8'))
        print(f"Dataset present: {len(data)} exemples")
    else:
        print("Dataset absent, création... ")
        p = create_dataset()
        print(f"Dataset créé: {p}")

    # Prompts
    sample = build_prompt('question_answering', 'Comment réinitialiser mon mot de passe ?')
    print("Sample prompt:", sample)

    # Clean response utility
    cleaned = clean_response("Répondu : Répondu : Comment...")
    print("Cleaned example:", cleaned)

    # FastAPI service sanity without model download
    from app.api.v1.dependencies import get_knowledge, get_llm_service
    from app.api.v1.routes.health import health
    from app.schemas.chat import ChatRequest
    from app.core.config import get_settings
    from app.services.evaluation_service import MODEL_CARDS

    health_payload = health(get_settings(), get_knowledge())
    print("API health:", health_payload.model_dump())
    print("Model configs:", [card.name for card in MODEL_CARDS])

    response = get_llm_service().generate(
        ChatRequest(message="Comment reconnaître un email de phishing ?", task="cybersecurity")
    )
    print("Sample API answer:", response.answer[:120])

    print("Checks passed (ne couvre pas le chargement des modèles).")


if __name__ == '__main__':
    main()
