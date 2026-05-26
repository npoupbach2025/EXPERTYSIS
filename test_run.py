"""Script de vérification rapide pour valider les imports et le dataset local.

Ce script n'essaie PAS de charger les modèles Hugging Face pour éviter
les téléchargements lourds. Il vérifie les points essentiels du projet.
"""
import json
from src.utils import ensure_directories, DATA_DIR
from src.dataset_builder import create_dataset
from src.prompt_templates import build_prompt
from src.model_loader import MODEL_CONFIGS
from src.inference import clean_response
from pathlib import Path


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

    # Model configs sanity
    print("Model configs:", list(MODEL_CONFIGS.keys()))

    # Clean response utility
    cleaned = clean_response("Répondu : Répondu : Comment...", sample)
    print("Cleaned example:", cleaned)

    print("Checks passed (ne couvre pas le chargement des modèles).")


if __name__ == '__main__':
    main()
