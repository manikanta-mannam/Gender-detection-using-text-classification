"""Utilities for saving and loading per-model evaluation metrics."""
import json
from pathlib import Path
from typing import Dict, Any

from src.config import METRICS_PATH


def save_metrics(metrics: Dict[str, Any], path: Path = METRICS_PATH) -> None:
    """Serialize a metrics dictionary to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_metrics(path: Path = METRICS_PATH) -> Dict[str, Any]:
    """Load metrics from a JSON file. Returns empty dict if file not found."""
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
