import argparse
from pathlib import Path

from src.config import BEST_MODEL_PATH
from src.model_utils import load_pipeline_model


def predict_text(text: str, model_path: Path = BEST_MODEL_PATH) -> str:
    """Load a saved model pipeline and predict the gender label for a text sample."""
    model = load_pipeline_model(model_path)
    prediction = model.predict([text])
    return prediction[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict gender from text using a trained gender classifier.")
    parser.add_argument("text", type=str, help="Text input for gender prediction.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help="Path to the saved model pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction = predict_text(args.text, model_path=Path(args.model_path))
    print(f"Predicted gender: {prediction}")


if __name__ == "__main__":
    main()
