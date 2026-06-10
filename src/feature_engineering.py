from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.config import PROCESSED_DATA_PATH
from src.data_loader import load_dataset


def load_processed_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the cleaned and preprocessed dataset."""
    path = path or PROCESSED_DATA_PATH
    df = load_dataset(path)
    if "clean_text" not in df.columns or "gender" not in df.columns:
        raise ValueError(
            f"Processed dataset at {path} must contain 'clean_text' and 'gender' columns. "
            "Run preprocessing first."
        )
    return df


def create_count_vectorizer(max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)) -> CountVectorizer:
    """Create a CountVectorizer for text data."""
    return CountVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words="english")


def create_tfidf_vectorizer(max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer for text data."""
    return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words="english")


def evaluate_vectorizer(
    vectorizer,
    texts,
    labels,
    classifier=None,
    cv: int = 5,
) -> Dict[str, float]:
    """Evaluate a vectorizer with a classifier using cross-validation."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000, random_state=42)

    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier),
    ])

    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    results = cross_validate(pipeline, texts, labels, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "accuracy": results["test_accuracy"].mean(),
        "precision": results["test_precision_macro"].mean(),
        "recall": results["test_recall_macro"].mean(),
        "f1_score": results["test_f1_macro"].mean(),
    }


def compare_vectorizers(
    df: pd.DataFrame,
    text_column: str = "clean_text",
    label_column: str = "gender",
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """Compare CountVectorizer and TF-IDF vectorizer performance."""
    texts = df[text_column].astype(str)
    labels = df[label_column].astype(str)

    count_vectorizer = create_count_vectorizer(max_features=max_features, ngram_range=ngram_range)
    tfidf_vectorizer = create_tfidf_vectorizer(max_features=max_features, ngram_range=ngram_range)

    count_metrics = evaluate_vectorizer(count_vectorizer, texts, labels)
    tfidf_metrics = evaluate_vectorizer(tfidf_vectorizer, texts, labels)

    results = pd.DataFrame(
        [
            {"vectorizer": "CountVectorizer", **count_metrics},
            {"vectorizer": "TfidfVectorizer", **tfidf_metrics},
        ]
    )
    return results


def run_feature_engineering(processed_path: Optional[Path] = None) -> None:
    """Load processed data and compare feature extraction methods."""
    df = load_processed_data(processed_path)
    result_df = compare_vectorizers(df)
    result_df.to_csv("feature_engineering_comparison.csv", index=False)
    print("Feature engineering comparison saved to feature_engineering_comparison.csv")
    print(result_df.to_string(index=False))
