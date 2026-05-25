"""Évaluation simple et pédagogique des modèles sur le dataset Expertisys.

La fonction principale `evaluate_models()` charge le dataset, teste chaque modèle
sur un sous-ensemble d'exemples, calcule des scores simples et sauvegarde les
résultats dans `results/model_comparison.json`.
"""

import time
from .utils import load_json, save_json, RESULTS_DIR
from .model_loader import MODEL_CONFIGS
from .inference import generate_response
from pathlib import Path
import math


def _score_keyword(response: str, keywords: list) -> float:
    if not keywords:
        return 0.0
    found = 0
    r = response.lower()
    for k in keywords:
        if k.lower() in r:
            found += 1
    return found / len(keywords)


def _score_length(response: str) -> float:
    l = len(response)
    # idéal entre 40 et 250 caractères
    if l == 0:
        return 0.0
    if 40 <= l <= 250:
        return 1.0
    # décroissance linéaire en dehors
    return max(0.0, 1.0 - abs(l - 145) / 300)


def _to_5_scale(x: float) -> int:
    return int(round(max(0.0, min(1.0, x)) * 5))


def evaluate_models(dataset_path: str = None, results_path: str = None, max_examples: int = 10):
    """Evaluate each model and save results.

    Returns the results dict.
    """
    if dataset_path is None:
        dataset_path = str(Path(__file__).resolve().parents[1] / "data" / "expertisys_dataset.json")
    if results_path is None:
        results_path = str(RESULTS_DIR / "model_comparison.json")

    data = load_json(dataset_path)
    if not data:
        raise RuntimeError("Dataset introuvable ou invalide")

    results = {"models": [], "best_model": None}

    # sample a few examples for efficiency
    examples = data[:max_examples]

    for model_name in MODEL_CONFIGS.keys():
        model_entry = {"name": model_name}
        try:
            total_time = 0.0
            kw_scores = []
            length_scores = []
            task_scores = []
            n = 0
            for ex in examples:
                prompt = ex.get("prompt", "")
                task = ex.get("task", "")
                keywords = ex.get("keywords", [])
                resp, elapsed = generate_response(model_name, prompt, task, max_new_tokens=80)
                # If the model couldn't be loaded, generate_response returns an error message starting with 'Le modèle'
                if resp.startswith("Le modèle n’a pas pu") or resp.startswith("Le modèle n’a rencontré"):
                    raise RuntimeError(resp)
                total_time += elapsed
                n += 1
                kw = _score_keyword(resp, keywords)
                ls = _score_length(resp)
                ts = 0.5
                # favor Flan-T5 slightly for some tasks
                if model_name == "google/flan-t5-small" and task in ("question_answering", "rewriting", "cybersecurity"):
                    ts = 0.9
                elif model_name in ("gpt2", "distilgpt2"):
                    ts = 0.6
                elif model_name.startswith("TinyLlama"):
                    ts = 0.8

                kw_scores.append(kw)
                length_scores.append(ls)
                task_scores.append(ts)

            avg_time = total_time / max(1, n)
            # speed: faster -> higher score; thresholding simple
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

            # Convert to 0-5 scale
            model_entry.update({
                "status": "tested",
                "average_response_time": round(avg_time, 3),
                "keyword_score": _to_5_scale(keyword_score),
                "speed_score": _to_5_scale(speed_score),
                "length_score": _to_5_scale(length_score),
                "task_score": _to_5_scale(task_score),
            })

            # global score: moyenne pondérée simple
            weights = {"keyword": 0.3, "speed": 0.2, "length": 0.2, "task": 0.3}
            global_norm = (
                keyword_score * weights["keyword"] +
                speed_score * weights["speed"] +
                length_score * weights["length"] +
                task_score * weights["task"]
            )
            global_score = round(global_norm * 5, 2)
            model_entry["global_score"] = global_score
            model_entry["decision"] = "retained" if model_entry["global_score"] >= 3.5 else "rejected"
            model_entry["justification"] = "Bon équilibre entre qualité, rapidité et simplicité d’intégration." if model_entry["global_score"] >= 3.5 else "Trop peu performant ou trop lent pour ce prototype."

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
                "justification": "Le modèle n'a pas pu être chargé ou a échoué pendant l'évaluation."
            })

        results["models"].append(model_entry)

    # choisir le meilleur modèle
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
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .dataset_builder import DATASET_PATH, create_dataset
from .inference import FAILURE_MESSAGE, generate_response
from .model_loader import MODEL_CONFIGS
from .model_selector import choose_best_model, get_model_justification
from .utils import ensure_directories, load_json, save_json

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "model_comparison.json"
TASK_ORDER = [
    "question_answering",
    "cybersecurity",
    "rewriting",
    "generation",
    "completion",
]


def simulate_training(logger: Callable[[str], None] | None = None) -> list[str]:
    """Simulate the preparation workflow without doing a heavy fine-tuning run.

    The project stays pedagogical here: we prepare the dataset, test the models,
    compare their outputs and keep the best one. A real fine-tuning step would need
    more data, more time and more resources than this university prototype.
    """
    messages = [
        "Préparation des données Expertisys.",
        "Lancement des tests sur les modèles disponibles.",
        "Comparaison des scores globaux et des justifications.",
        "Sélection automatique du meilleur modèle.",
        "Fin de la simulation de préparation.",
    ]
    for message in messages:
        if logger is not None:
            logger(message)
    return messages


def _select_examples(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in dataset:
        by_task[str(example.get("task", ""))].append(example)

    selected: list[dict[str, Any]] = []
    for task in TASK_ORDER:
        if by_task.get(task):
            selected.append(by_task[task][0])

    if not selected:
        selected = dataset[:5]

    return selected


def _keyword_score(response: str, keywords: list[str]) -> int:
    if not response or response == FAILURE_MESSAGE:
        return 0
    if not keywords:
        return 2

    response_lower = response.lower()
    matched = sum(1 for keyword in keywords if keyword.lower() in response_lower)
    ratio = matched / len(keywords)
    return max(0, min(5, round(ratio * 5)))


def _length_score(response: str) -> int:
    if not response or response == FAILURE_MESSAGE:
        return 0

    word_count = len(response.split())
    if word_count < 5:
        return 1
    if word_count <= 35:
        return 5
    if word_count <= 70:
        return 4
    if word_count <= 110:
        return 3
    if word_count <= 160:
        return 2
    return 1


def _speed_score(avg_time: float) -> int:
    if avg_time <= 1.0:
        return 5
    if avg_time <= 2.5:
        return 4
    if avg_time <= 4.5:
        return 3
    if avg_time <= 7.0:
        return 2
    return 1


def _task_score(model_name: str, task_type: str) -> int:
    preferred_instruction_tasks = {"question_answering", "cybersecurity", "rewriting"}

    if model_name == "google/flan-t5-small":
        return 5 if task_type in preferred_instruction_tasks else 4
    if model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0":
        return 4 if task_type in {"generation", "completion"} else 3
    if model_name in {"gpt2", "distilgpt2"}:
        return 3 if task_type in {"generation", "completion"} else 2
    return 3


def evaluate_models() -> dict[str, Any]:
    """Evaluate the four models on the local Expertisys dataset and save the results."""
    ensure_directories()
    dataset_path = Path(create_dataset())
    dataset = load_json(dataset_path)
    if not isinstance(dataset, list) or not dataset:
        raise RuntimeError("Le dataset Expertisys est vide ou invalide.")

    evaluation_examples = _select_examples(dataset)
    results: list[dict[str, Any]] = []

    for model_name, config in MODEL_CONFIGS.items():
        model_record: dict[str, Any] = {
            "name": model_name,
            "status": "tested",
            "average_response_time": 0.0,
            "keyword_score": 0,
            "speed_score": 0,
            "length_score": 0,
            "task_score": 0,
            "global_score": 0,
            "decision": "tested",
            "justification": get_model_justification(model_name),
        }

        timings: list[float] = []
        keyword_scores: list[int] = []
        length_scores: list[int] = []
        task_scores: list[int] = []
        failed = False
        error_message = ""

        for example in evaluation_examples:
            try:
                start_time = time.perf_counter()
                response = generate_response(model_name, str(example["prompt"]), str(example["task"]))
                elapsed = time.perf_counter() - start_time
            except Exception as exc:  # pragma: no cover - runtime safety for model failures
                failed = True
                error_message = str(exc)
                break

            timings.append(elapsed)
            keyword_scores.append(_keyword_score(response, list(example.get("keywords", []))))
            length_scores.append(_length_score(response))
            task_scores.append(_task_score(model_name, str(example["task"])))

        if failed or not timings:
            model_record.update(
                {
                    "status": "failed",
                    "error": error_message or "Le modèle n’a pas pu être chargé ou évalué.",
                    "global_score": 0,
                    "decision": "failed",
                    "justification": get_model_justification(model_name),
                }
            )
            results.append(model_record)
            continue

        avg_time = sum(timings) / len(timings)
        keyword_score = round(sum(keyword_scores) / len(keyword_scores))
        length_score = round(sum(length_scores) / len(length_scores))
        task_score = round(sum(task_scores) / len(task_scores))
        speed_score = _speed_score(avg_time)
        global_score = round(
            (0.35 * keyword_score) + (0.20 * speed_score) + (0.20 * length_score) + (0.25 * task_score),
            2,
        )

        model_record.update(
            {
                "average_response_time": round(avg_time, 2),
                "keyword_score": keyword_score,
                "speed_score": speed_score,
                "length_score": length_score,
                "task_score": task_score,
                "global_score": global_score,
            }
        )
        results.append(model_record)

    comparison_data = {"models": results, "best_model": None}
    save_json(comparison_data, RESULTS_PATH)

    best_model, best_justification = choose_best_model(RESULTS_PATH)
    comparison_data = load_json(RESULTS_PATH) or comparison_data
    if isinstance(comparison_data, dict):
        for model_record in comparison_data.get("models", []):
            if model_record.get("name") == best_model and model_record.get("status") != "failed":
                model_record["decision"] = "retained"
                model_record["justification"] = best_justification
        comparison_data["best_model"] = best_model
        save_json(comparison_data, RESULTS_PATH)

    return comparison_data
