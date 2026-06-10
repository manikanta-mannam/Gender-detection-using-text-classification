import argparse
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import BEST_MODEL_PATH, PROCESSED_DATA_PATH
from src.data_loader import load_dataset
from src.model_utils import load_pipeline_model
from src.preprocessing import split_data


def evaluate_model(model, df, label_column: str = "gender") -> None:
    """Evaluate a saved model against a holdout test split."""
    _, X_test, _, y_test = split_data(df)
    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved gender detection model.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="Path to the saved model pipeline.",
    )
    parser.add_argument(
        "--processed-path",
        type=str,
        default=str(PROCESSED_DATA_PATH),
        help="Path to the processed CSV file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_pipeline_model(Path(args.model_path))
    df = load_dataset(Path(args.processed_path))
    evaluate_model(model, df)


if __name__ == "__main__":
    main()
