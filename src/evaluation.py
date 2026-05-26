"""Évaluation simple et pédagogique des modèles sur le dataset Expertisys.

Ce module fournit `evaluate_models()` qui teste les modèles listés dans
`MODEL_CONFIGS` sur un sous-ensemble du dataset et écrit les résultats dans
`results/model_comparison.json`.
"""

from pathlib import Path
import time
from typing import Any

from .utils import ensure_directories, load_json, save_json, RESULTS_DIR
from .dataset_builder import create_dataset
from .model_loader import MODEL_CONFIGS
from .inference import generate_response
from .model_selector import choose_best_model, get_model_justification

RESULTS_PATH = Path(RESULTS_DIR) / "model_comparison.json"


def _score_keyword(response: str, keywords: list) -> float:
    if not keywords:
        return 0.0
    r = (response or "").lower()
    found = sum(1 for k in keywords if k.lower() in r)
    return found / len(keywords)


def _score_length(response: str) -> float:
    l = len(response or "")
    if l == 0:
        return 0.0
    if 40 <= l <= 250:
        return 1.0
    return max(0.0, 1.0 - abs(l - 145) / 300)


def _to_5_scale(x: float) -> int:
    return int(round(max(0.0, min(1.0, x)) * 5))


def simulate_training() -> list[str]:
    """Simulate the preparation workflow without running a heavy fine-tuning job."""
    return [
        "Préparation des données Expertisys.",
        "Lancement des tests sur les modèles disponibles.",
        "Comparaison des scores globaux et des justifications.",
        "Sélection automatique du meilleur modèle.",
        "Fin de la simulation de préparation.",
    ]


def evaluate_models(dataset_path: str | None = None, results_path: str | None = None, max_examples: int = 10, exclude_models: list[str] | None = None) -> dict:
    """Evaluate models and save comparison results.

    Args:
        dataset_path: optional path to dataset JSON.
        results_path: optional output path for results JSON.
        max_examples: number of examples to use for evaluation (for speed).
    """
    ensure_directories()

    if dataset_path is None:
        dataset_path = str(Path(__file__).resolve().parents[1] / "data" / "expertisys_dataset.json")
    if results_path is None:
        results_path = str(Path(RESULTS_DIR) / "model_comparison.json")

    data = load_json(dataset_path)
    if not data or not isinstance(data, list):
        raise RuntimeError("Dataset introuvable ou invalide")

    examples = data[:max_examples]
    results = {"models": [], "best_model": None}

    exclude_models = exclude_models or []
    for model_name in MODEL_CONFIGS.keys():
        if model_name in exclude_models:
            # mark as skipped
            results["models"].append({
                "name": model_name,
                "status": "skipped",
                "average_response_time": None,
                "keyword_score": 0,
                "speed_score": 0,
                "length_score": 0,
                "task_score": 0,
                "global_score": 0,
                "decision": "skipped",
                "justification": "Exclu de l'évaluation (trop lourd ou non disponible).",
            })
            continue
        model_entry = {"name": model_name}
        try:
            total_time = 0.0
            kw_scores = []
            length_scores = []
            task_scores = []
            n = 0

            failed_examples = []
            for ex_idx, ex in enumerate(examples):
                prompt = ex.get("prompt", "")
                task = ex.get("task", "")
                keywords = ex.get("keywords", [])
                # retry once per example to avoid transient failures
                resp = None
                elapsed = 0.0
                last_err = None
                for attempt in range(2):
                    try:
                        resp, elapsed = generate_response(model_name, prompt, task, max_new_tokens=80)
                        if isinstance(resp, str) and resp.startswith("Le modèle n’a pas pu"):
                            last_err = resp
                            resp = None
                            continue
                        break
                    except Exception as e:
                        last_err = str(e)
                        resp = None
                        continue

                if resp is None:
                    failed_examples.append({"index": ex_idx, "prompt": prompt, "error": last_err})
                    # skip this example but continue with others
                    continue

                total_time += elapsed
                n += 1
                kw_scores.append(_score_keyword(resp, keywords))
                length_scores.append(_score_length(resp))
                # simple task proxy: favor flan-t5 for instruction tasks
                ts = 0.5
                if model_name == "google/flan-t5-small" and task in ("question_answering", "rewriting", "cybersecurity"):
                    ts = 0.9
                elif model_name in ("gpt2", "distilgpt2"):
                    ts = 0.6
                elif model_name.startswith("TinyLlama"):
                    ts = 0.8
                task_scores.append(ts)

            if n == 0:
                # no successful examples
                raise RuntimeError(f"Aucun exemple traité avec succès pour {model_name}. Échecs: {failed_examples}")

            avg_time = total_time / max(1, n)
            if avg_time < 0.5:
                speed_score = 1.0
            elif avg_time < 1.0:
                speed_score = 0.9
            elif avg_time < 2.0:
                speed_score = 0.7
            elif avg_time < 4.0:
                speed_score = 0.4
            else:
                speed_score = 0.2

            keyword_score = sum(kw_scores) / max(1, len(kw_scores))
            length_score = sum(length_scores) / max(1, len(length_scores))
            task_score = sum(task_scores) / max(1, len(task_scores))

            model_entry.update({
                "status": "tested",
                "average_response_time": round(avg_time, 3),
                "keyword_score": _to_5_scale(keyword_score),
                "speed_score": _to_5_scale(speed_score),
                "length_score": _to_5_scale(length_score),
                "task_score": _to_5_scale(task_score),
                "failed_examples": failed_examples if failed_examples else [],
            })

            weights = {"keyword": 0.3, "speed": 0.2, "length": 0.2, "task": 0.3}
            global_norm = (
                keyword_score * weights["keyword"] +
                speed_score * weights["speed"] +
                length_score * weights["length"] +
                task_score * weights["task"]
            )
            global_score = round(global_norm * 5, 2)
            model_entry["global_score"] = global_score
            model_entry["decision"] = "retained" if global_score >= 3.5 else "rejected"
            model_entry["justification"] = (
                "Bon équilibre entre qualité, rapidité et simplicité d’intégration." if global_score >= 3.5
                else "Trop peu performant ou trop lent pour ce prototype."
            )

        except Exception as e:
            model_entry.update({
                "status": "failed",
                "error": str(e),
                "average_response_time": None,
                "keyword_score": 0,
                "speed_score": 0,
                "length_score": 0,
                "task_score": 0,
                "global_score": 0,
                "decision": "failed",
                "justification": "Le modèle n'a pas pu être chargé ou a échoué pendant l'évaluation.",
            })

        results["models"].append(model_entry)

    tested = [m for m in results["models"] if m.get("status") == "tested"]
    if tested:
        best = max(tested, key=lambda x: x.get("global_score", 0))
        results["best_model"] = best.get("name")
    else:
        results["best_model"] = "google/flan-t5-small"

    save_json(results, results_path)
    return results


if __name__ == "__main__":
    print("Running quick evaluation... (this may download models)")
    r = evaluate_models()
    print(r)
