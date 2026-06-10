import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.deep_learning import train_lstm_model


def main() -> None:
    """Run LSTM model training."""
    train_lstm_model()


if __name__ == "__main__":
    main()
