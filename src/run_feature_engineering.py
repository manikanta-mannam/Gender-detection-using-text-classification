import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import run_feature_engineering


def main() -> None:
    """Execute the feature engineering comparison pipeline."""
    run_feature_engineering()


if __name__ == "__main__":
    main()
