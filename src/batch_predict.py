"""Batch prediction utilities for gender detection."""
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH
from src.model_utils import load_pipeline_model


def predict_batch(
    df: pd.DataFrame,
    text_column: str = "text",
    model_path: Path = BEST_MODEL_PATH,
) -> pd.DataFrame:
    """Load the best model and run predictions on a DataFrame.

    Args:
        df: DataFrame containing at least one text column.
        text_column: Name of the column that holds the text to classify.
        model_path: Path to the saved sklearn Pipeline (joblib).

    Returns:
        A copy of the input DataFrame with two new columns:
        - ``predicted_gender``: the predicted class label.
        - ``confidence``: the probability of the predicted class (0–1).
    """
    model = load_pipeline_model(model_path)
    texts = df[text_column].astype(str).tolist()

    predictions = model.predict(texts)

    # Confidence = probability of the predicted class
    try:
        proba = model.predict_proba(texts)
        classes = list(model.classes_)
        confidence = [
            round(float(proba[i][classes.index(pred)]), 4)
            for i, pred in enumerate(predictions)
        ]
    except AttributeError:
        # Model doesn't support predict_proba
        confidence = [None] * len(predictions)

    result = df.copy()
    result["predicted_gender"] = predictions
    result["confidence"] = confidence
    return result
