from pathlib import Path
import requests
import pandas as pd

from src.config import RAW_DATA_DIR, RAW_DATA_PATH, PROCESSED_DATA_DIR


def ensure_data_dirs() -> None:
    """Create the raw and processed data directories if they do not exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset(url: str, target_path: Path = RAW_DATA_PATH) -> Path:
    """Download a dataset from a public URL into the raw data folder."""
    ensure_data_dirs()
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    target_path.write_bytes(response.content)
    return target_path


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the dataset from CSV into a pandas DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {path}. Place a CSV file in data/raw or use download_dataset()."
        )
    return pd.read_csv(path)
