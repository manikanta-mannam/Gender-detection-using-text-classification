import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import RAW_DATA_PATH
from src.preprocessing import preprocess_and_save


def main() -> None:
    """Run the preprocessing pipeline and produce a cleaned CSV file."""
    raw_path = RAW_DATA_PATH
    output_path = preprocess_and_save(raw_path=raw_path)
    print(f"Processed data saved to: {output_path}")


if __name__ == "__main__":
    main()
