from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "gender_text.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "gender_text_processed.csv"
MODEL_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "gender_detector.joblib"
LR_MODEL_PATH = MODEL_DIR / "gender_detector_lr.joblib"
NB_MODEL_PATH = MODEL_DIR / "gender_detector_nb.joblib"
RF_MODEL_PATH = MODEL_DIR / "gender_detector_rf.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
LSTM_MODEL_PATH = MODEL_DIR / "gender_detector_lstm.h5"
LSTM_TOKENIZER_PATH = MODEL_DIR / "tokenizer.joblib"
