from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from src.config import PROCESSED_DATA_PATH
from src.data_loader import load_dataset


def load_processed_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the cleaned dataset from the processed data directory."""
    path = path or PROCESSED_DATA_PATH
    df = load_dataset(path)
    if "clean_text" not in df.columns:
        raise ValueError(
            f"Processed dataset at {path} must contain a 'clean_text' column. "
            "Run preprocessing first."
        )
    return df


def describe_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Compute a high-level overview of the dataset."""
    return {
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "column_names": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "gender_counts": df["gender"].value_counts().to_dict() if "gender" in df.columns else {},
    }


def gender_distribution(df: pd.DataFrame, label_column: str = "gender") -> pd.Series:
    """Return the frequency of each gender label."""
    return df[label_column].value_counts()


def plot_gender_distribution(df: pd.DataFrame, label_column: str = "gender") -> plt.Figure:
    """Create a bar plot showing gender label distribution."""
    counts = gender_distribution(df, label_column)
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, palette="pastel", ax=ax)
    ax.set_title("Gender Distribution")
    ax.set_xlabel(label_column.capitalize())
    ax.set_ylabel("Count")
    for i, value in enumerate(counts.values):
        ax.text(i, value + max(counts.values) * 0.01, str(value), ha="center")
    plt.tight_layout()
    return fig


def build_word_frequency(
    df: pd.DataFrame,
    text_column: str = "clean_text",
    label: Optional[str] = None,
    label_column: str = "gender",
    top_n: int = 20,
) -> Dict[str, int]:
    """Build a frequency map of words from text data."""
    if label is not None:
        df = df[df[label_column] == label]

    all_words = " ".join(df[text_column].astype(str).tolist()).split()
    return dict(Counter(all_words).most_common(top_n))


def plot_top_words(freq: Dict[str, int], title: str = "Top Words") -> plt.Figure:
    """Plot the most common words in the dataset."""
    items = list(freq.items())
    words, counts = zip(*items) if items else ([], [])
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=list(counts), y=list(words), palette="viridis", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Word")
    plt.tight_layout()
    return fig


def generate_wordcloud(
    df: pd.DataFrame,
    text_column: str = "clean_text",
    label: Optional[str] = None,
    label_column: str = "gender",
    max_words: int = 150,
) -> WordCloud:
    """Generate a word cloud object from the text column."""
    if label is not None:
        df = df[df[label_column] == label]

    text = " ".join(df[text_column].astype(str).tolist())
    return WordCloud(width=800, height=400, background_color="white", max_words=max_words).generate(text)


def plot_wordcloud(wordcloud: WordCloud, title: str = "Word Cloud") -> plt.Figure:
    """Render a word cloud using matplotlib."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def run_eda(processed_path: Optional[Path] = None) -> None:
    """Run the EDA pipeline and display summary charts."""
    df = load_processed_data(processed_path)
    summary = describe_dataset(df)
    print("Dataset summary:")
    for key, value in summary.items():
        print(f"- {key}: {value}")

    fig1 = plot_gender_distribution(df)
    fig1.savefig("eda_gender_distribution.png")
    print("Saved gender distribution plot to eda_gender_distribution.png")

    frequency = build_word_frequency(df)
    fig2 = plot_top_words(frequency, title="Top Words in Cleaned Text")
    fig2.savefig("eda_top_words.png")
    print("Saved top words plot to eda_top_words.png")

    wc = generate_wordcloud(df)
    fig3 = plot_wordcloud(wc, title="Text Word Cloud")
    fig3.savefig("eda_wordcloud.png")
    print("Saved word cloud to eda_wordcloud.png")
