import re
from pathlib import Path
from typing import List, Optional, Tuple

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DATA_PATH
from src.data_loader import load_dataset


def download_nltk_resources() -> None:
    """Download required NLTK resources used for text preprocessing."""
    resources = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]
    for resource in resources:
        nltk.download(resource, quiet=True)


def find_text_column(df: pd.DataFrame, candidate_columns: Optional[List[str]] = None) -> str:
    """Identify the best text column to use when a text column is not explicitly provided."""
    if candidate_columns is None:
        candidate_columns = ["text", "name", "username", "bio", "description", "comment"]

    for column in candidate_columns:
        if column in df.columns:
            return column

    text_columns = [col for col in df.columns if df[col].dtype == object and col != "gender"]
    if text_columns:
        return text_columns[0]

    raise ValueError("Could not find a suitable text column in the dataset.")


def standardize_labels(df: pd.DataFrame, label_column: str = "gender") -> pd.DataFrame:
    """Standardize gender labels to consistent 'Male' / 'Female' strings."""
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' is not present in the dataset.")

    mapping = {
        "m": "Male", "male": "Male", "Male": "Male", "MALE": "Male",
        "f": "Female", "female": "Female", "Female": "Female", "FEMALE": "Female",
    }
    labels = df[label_column].astype(str).str.strip()
    df = df.copy()
    df[label_column] = labels.map(mapping).fillna(labels)
    return df


def clean_text(text: str) -> str:
    """Clean raw text by removing noise, stopwords, and applying lemmatization."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"#[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [token for token in tokens if token not in stop_words]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return " ".join(tokens)


def preprocess_dataframe(
    df: pd.DataFrame,
    text_column: Optional[str] = None,
    label_column: str = "gender",
    output_column: str = "clean_text",
) -> pd.DataFrame:
    """Preprocess the dataset and return a cleaned DataFrame ready for training.

    If a 'name' column exists alongside the text column, the name is prepended
    to the text so the model also learns name-based patterns.
    """
    if text_column is None:
        text_column = find_text_column(df)

    df = df.copy()
    df = standardize_labels(df, label_column=label_column)

    df[text_column] = df[text_column].astype(str).str.strip()

    # Combine name + text so name-only queries also match
    if "name" in df.columns and text_column != "name":
        df["_combined"] = (
            df["name"].astype(str).str.strip() + " " + df[text_column].astype(str).str.strip()
        )
        source_column = "_combined"
    else:
        source_column = text_column

    df = df.dropna(subset=[text_column, label_column])
    df = df.drop_duplicates(subset=[text_column, label_column])

    df[output_column] = df[source_column].apply(clean_text)
    df = df[df[output_column].str.len() > 0].reset_index(drop=True)

    keep_cols = [text_column, output_column, label_column]
    if "name" in df.columns and "name" not in keep_cols:
        keep_cols = ["name"] + keep_cols
    return df[[c for c in keep_cols if c in df.columns]]



def save_processed_data(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> Path:
    """Save the cleaned dataset to the processed data directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def split_data(
    df: pd.DataFrame,
    text_column: str = "clean_text",
    label_column: str = "gender",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split the data into training and validation sets.

    Falls back to non-stratified split when any class has fewer than 2 samples.
    """
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError("Dataset must contain the chosen text and label columns.")

    min_class_count = df[label_column].value_counts().min()
    use_stratify = min_class_count >= 2

    X_train, X_test, y_train, y_test = train_test_split(
        df[text_column],
        df[label_column],
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_column] if use_stratify else None,
    )
    return X_train, X_test, y_train, y_test


def preprocess_and_save(
    raw_path: Optional[Path] = None,
    text_column: Optional[str] = None,
    label_column: str = "gender",
    output_column: str = "clean_text",
) -> Path:
    """Load raw data, preprocess it, and save the result to disk."""
    download_nltk_resources()
    df = load_dataset(raw_path) if raw_path is not None else load_dataset()
    processed_df = preprocess_dataframe(df, text_column=text_column, label_column=label_column, output_column=output_column)
    return save_processed_data(processed_df)
