import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.eda import run_eda


def main() -> None:
    """Execute the exploratory data analysis pipeline."""
    run_eda()


if __name__ == "__main__":
    main()
