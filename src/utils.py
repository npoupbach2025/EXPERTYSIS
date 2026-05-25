import json
import os
import time
from pathlib import Path

# Chemins relatifs au projet
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def ensure_directories():
    """Create data and results directories if they don't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    """Load a JSON file and return its content. Returns None if the file is missing or invalid."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_json(data, path):
    """Save Python data as pretty JSON to the given path."""
    ensure_directories()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def format_time(seconds: float) -> str:
    """Return a human-friendly time string for seconds."""
    if seconds is None:
        return "-"
    if seconds < 1:
        return f"{seconds*1000:.0f} ms"
    return f"{seconds:.2f} s"
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SRC_DIR = PROJECT_ROOT / "src"


def ensure_directories() -> None:
    """Create the folders used by the project if they are missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Any:
    """Load a JSON file and return a safe empty structure if it cannot be read."""
    file_path = Path(path)
    if not file_path.exists():
        return None

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return None


def save_json(data: Any, path: str | Path) -> None:
    """Save data as formatted JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def format_time(seconds: float | int | None) -> str:
    """Format a duration for display in the interface."""
    if seconds is None:
        return "N/A"
    return f"{float(seconds):.2f} s"
