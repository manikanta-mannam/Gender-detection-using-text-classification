"""Training pipeline: trains 3 classifiers using FeatureUnion of char + word n-grams.

Character n-gram TF-IDF captures name-level patterns (endings like -a, -ia, -na → Female;
-an, -er, -on → Male). Word n-gram TF-IDF captures bio-description patterns.
Combining both gives strong performance on both name-only and bio-text inputs.
"""
import argparse
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from src.config import (
    BEST_MODEL_PATH,
    LR_MODEL_PATH,
    METRICS_PATH,
    NB_MODEL_PATH,
    PROCESSED_DATA_PATH,
    RF_MODEL_PATH,
)
from src.data_loader import load_dataset
from src.metrics_utils import save_metrics
from src.model_utils import save_pipeline_model
from src.preprocessing import split_data


# ---------------------------------------------------------------------------
# Feature extractors
# ---------------------------------------------------------------------------

def _word_tfidf(max_features: int = 8000) -> TfidfVectorizer:
    """Word-level TF-IDF — captures bio/description patterns."""
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        max_features=max_features,
        sublinear_tf=True,
        min_df=1,
    )


def _char_tfidf(max_features: int = 8000) -> TfidfVectorizer:
    """Character n-gram TF-IDF — captures name-level patterns like endings.

    e.g. -sneha → 'ne', 'eh', 'ha' → female signal
         -rahul → 'ah', 'hu', 'ul' → male signal
    """
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        max_features=max_features,
        sublinear_tf=True,
        min_df=1,
    )


def _combined_features() -> FeatureUnion:
    """Combine word + character TF-IDF features."""
    return FeatureUnion([
        ("word", _word_tfidf()),
        ("char", _char_tfidf()),
    ])


# ---------------------------------------------------------------------------
# Pipeline factories
# ---------------------------------------------------------------------------

def build_lr_pipeline() -> Pipeline:
    """Logistic Regression on combined word + char TF-IDF."""
    return Pipeline([
        ("features", _combined_features()),
        ("scaler", MaxAbsScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000, random_state=42, C=5.0, solver="lbfgs",
        )),
    ])


def build_nb_pipeline() -> Pipeline:
    """Complement Naïve Bayes on combined word + char TF-IDF.

    ComplementNB handles imbalanced classes better than MultinomialNB.
    Requires non-negative features — MaxAbsScaler keeps TF-IDF non-negative.
    """
    return Pipeline([
        ("features", _combined_features()),
        ("scaler", MaxAbsScaler()),
        ("classifier", ComplementNB(alpha=0.1)),
    ])


def build_gb_pipeline() -> Pipeline:
    """Gradient Boosting on word TF-IDF (char n-grams too slow for GB)."""
    return Pipeline([
        ("features", _word_tfidf(max_features=3000)),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42,
        )),
    ])


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train_classifier(
    processed_path: Path = PROCESSED_DATA_PATH,
    output_path: Path = BEST_MODEL_PATH,
) -> None:
    """Train all three classifiers, save individual models, persist metrics, and
    copy the best-scoring model to *output_path*."""

    df = load_dataset(processed_path)
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Classes          : {sorted(y_train.unique())}")

    candidates = {
        "Logistic Regression": (build_lr_pipeline(), LR_MODEL_PATH),
        "Complement Naive Bayes": (build_nb_pipeline(), NB_MODEL_PATH),
        "Gradient Boosting": (build_gb_pipeline(), RF_MODEL_PATH),
    }

    all_metrics: dict = {}
    best_name: str = ""
    best_f1: float = -1.0
    best_pipeline: Pipeline = None  # type: ignore[assignment]

    for name, (pipeline, model_path) in candidates.items():
        print(f"\n{'='*60}")
        print(f"Training: {name}")
        pipeline.fit(X_train, y_train)
        save_pipeline_model(pipeline, model_path)

        y_pred = pipeline.predict(X_test)
        report = classification_report(
            y_test, y_pred, digits=4, output_dict=True, zero_division=0
        )
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        all_metrics[name] = {
            "accuracy": round(report["accuracy"], 4),
            "precision_macro": round(report["macro avg"]["precision"], 4),
            "recall_macro":    round(report["macro avg"]["recall"], 4),
            "f1_macro":        round(macro_f1, 4),
            "report":          report,
        }

        print(classification_report(y_test, y_pred, digits=4, zero_division=0))

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_pipeline = pipeline

    # Save best model to canonical path
    save_pipeline_model(best_pipeline, output_path)
    save_metrics(all_metrics)

    print(f"\n{'='*60}")
    print(f"Best model : {best_name}  (macro F1 = {best_f1:.4f})")
    print(f"Saved to   : {output_path}")
    print(f"Metrics    : {METRICS_PATH}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the gender detection models.")
    parser.add_argument(
        "--processed-path", type=str, default=str(PROCESSED_DATA_PATH),
        help="Path to the processed CSV file.",
    )
    parser.add_argument(
        "--output-path", type=str, default=str(BEST_MODEL_PATH),
        help="Path where the best model pipeline will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_classifier(
        processed_path=Path(args.processed_path),
        output_path=Path(args.output_path),
    )


if __name__ == "__main__":
    main()
