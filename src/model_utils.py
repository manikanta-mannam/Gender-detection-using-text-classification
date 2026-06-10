from pathlib import Path

import joblib

from src.config import MODEL_DIR


def ensure_model_dir() -> None:
    """Ensure the model directory exists."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def save_pipeline_model(model, path: Path) -> Path:
    """Save a scikit-learn pipeline or estimator using joblib."""
    ensure_model_dir()
    joblib.dump(model, path)
    return path


def load_pipeline_model(path: Path):
    """Load a saved scikit-learn pipeline or estimator."""
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found at {path}")
    return joblib.load(path)


def save_tokenizer(tokenizer, path: Path) -> Path:
    """Save a tokenizer object using joblib."""
    ensure_model_dir()
    joblib.dump(tokenizer, path)
    return path


def load_tokenizer(path: Path):
    """Load a saved tokenizer object."""
    if not path.exists():
        raise FileNotFoundError(f"Saved tokenizer not found at {path}")
    return joblib.load(path)


def load_keras_model(path: Path):
    """Load a saved Keras model from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Saved Keras model not found at {path}")
    try:
        from tensorflow.keras.models import load_model as keras_load_model
    except ImportError as exc:
        raise ImportError("TensorFlow is required to load Keras models. Install tensorflow or skip Keras model loading.") from exc
    return keras_load_model(str(path))
