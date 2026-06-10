from pathlib import Path

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (LSTM, Bidirectional, Dense, Dropout, Embedding,
                                     GlobalMaxPool1D)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from src.config import LSTM_MODEL_PATH, LSTM_TOKENIZER_PATH, PROCESSED_DATA_PATH
from src.data_loader import load_dataset
from src.model_utils import save_tokenizer


LABEL_MAPPING = {"male": 1, "female": 0}


def build_lstm_model(vocab_size: int, embedding_dim: int, input_length: int) -> Sequential:
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=input_length),
            Bidirectional(LSTM(64, return_sequences=True)),
            GlobalMaxPool1D(),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def prepare_tokenizer(texts, vocab_size: int = 10000):
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def encode_texts(tokenizer, texts, max_len: int = 100):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")


def encode_labels(labels):
    cleaned = labels.astype(str).str.strip().str.lower()
    mapped = cleaned.map(LABEL_MAPPING)
    if mapped.isna().any():
        raise ValueError("Labels must map to 'male' or 'female'.")
    return mapped.values


def train_lstm_model(
    processed_path: Path = PROCESSED_DATA_PATH,
    output_path: Path = LSTM_MODEL_PATH,
    tokenizer_path: Path = LSTM_TOKENIZER_PATH,
    vocab_size: int = 10000,
    max_length: int = 100,
    batch_size: int = 32,
    epochs: int = 10,
) -> None:
    df = load_dataset(processed_path)
    df = df.dropna(subset=["clean_text", "gender"]).reset_index(drop=True)
    x = df["clean_text"].astype(str)
    y = encode_labels(df["gender"])

    tokenizer = prepare_tokenizer(x, vocab_size=vocab_size)
    x_encoded = encode_texts(tokenizer, x, max_len=max_length)
    x_train, x_val, y_train, y_val = train_test_split(
        x_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_lstm_model(vocab_size=vocab_size, embedding_dim=128, input_length=max_length)
    callback = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[callback],
        verbose=2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    save_tokenizer(tokenizer, tokenizer_path)
    print(f"LSTM model saved to {output_path}")
    print(f"Tokenizer saved to {tokenizer_path}")


if __name__ == "__main__":
    train_lstm_model()
