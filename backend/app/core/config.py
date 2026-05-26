"""Runtime configuration for the Expertisys backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Small settings object without extra runtime dependencies."""

    app_name: str
    app_version: str
    backend_root: Path
    project_root: Path
    model_name: str
    enable_model: bool
    max_prompt_chars: int
    max_response_chars: int
    log_dir: Path
    faq_path: Path
    evaluation_dataset_path: Path
    cors_origins: tuple[str, ...]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    backend_root = Path(__file__).resolve().parents[2]
    project_root = backend_root.parent
    app_data = backend_root / "app" / "data"

    origins_raw = os.getenv(
        "EXPERTYSIS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    origins = tuple(origin.strip() for origin in origins_raw.split(",") if origin.strip())

    return Settings(
        app_name="Expertisys Assistant API",
        app_version="1.0.0",
        backend_root=backend_root,
        project_root=project_root,
        model_name=os.getenv("EXPERTYSIS_MODEL_NAME", "google/flan-t5-small"),
        enable_model=_env_bool("EXPERTYSIS_ENABLE_MODEL", True),
        max_prompt_chars=_env_int("EXPERTYSIS_MAX_PROMPT_CHARS", 2000),
        max_response_chars=_env_int("EXPERTYSIS_MAX_RESPONSE_CHARS", 1200),
        log_dir=Path(os.getenv("EXPERTYSIS_LOG_DIR", str(project_root / "runtime" / "logs"))),
        faq_path=Path(os.getenv("EXPERTYSIS_FAQ_PATH", str(app_data / "faq.json"))),
        evaluation_dataset_path=Path(
            os.getenv("EXPERTYSIS_EVALUATION_DATASET_PATH", str(app_data / "evaluation_dataset.json"))
        ),
        cors_origins=origins,
    )

