# 🔮 GenderLens — Gender Detection Using Text Classification

> **AI-powered gender detection from names, bios, and text descriptions**  
> Built with TF-IDF (word + character n-grams) and ensemble classifiers, served via a premium 4-tab Streamlit UI.

---

## 📸 App Preview

The app features a dark-gradient premium UI with 4 interactive tabs:

| Tab | Description |
|-----|-------------|
| 🔮 **Predict** | Enter any name or bio → get gender prediction with confidence % |
| 📊 **Batch Upload** | Upload a CSV → download predictions for every row |
| 📈 **Model Performance** | Compare all 3 models with accuracy, F1, precision, recall charts |
| 🔍 **EDA** | Gender distribution, top-words bar chart, per-gender word clouds |

---

## 🎯 Project Overview

This project builds a **complete end-to-end gender detection pipeline** using text classification.

- **Input:** Names, usernames, bios, or any free-form text
- **Output:** Gender label (`Male` / `Female`) + confidence probability
- **Approach:** FeatureUnion of character n-gram + word n-gram TF-IDF, evaluated across 3 classifiers
- **Best accuracy:** **91.2%** (Complement Naive Bayes on 57 test samples)

---

## 🗂️ Project Structure

```
Gender_detection using text & classification/
│
├── data/
│   ├── raw/
│   │   └── gender_text.csv             # 350+ labelled samples (name + bio + gender)
│   └── processed/
│       └── gender_text_processed.csv   # Cleaned data with name+text combined features
│
├── models/
│   ├── gender_detector.joblib          # Best model (auto-selected by F1)
│   ├── gender_detector_lr.joblib       # Logistic Regression model
│   ├── gender_detector_nb.joblib       # Complement Naive Bayes model
│   ├── gender_detector_rf.joblib       # Gradient Boosting model
│   └── metrics.json                    # Per-model evaluation metrics
│
├── src/
│   ├── config.py                       # All path constants
│   ├── data_loader.py                  # CSV loading utilities
│   ├── preprocessing.py                # Text cleaning + name+text combination
│   ├── train.py                        # 3-model training with FeatureUnion TF-IDF
│   ├── evaluate.py                     # Evaluation metrics and reports
│   ├── predict.py                      # Single-sample CLI prediction
│   ├── batch_predict.py                # Batch CSV prediction with confidence scores
│   ├── metrics_utils.py                # Save/load metrics.json
│   ├── model_utils.py                  # joblib save/load helpers
│   ├── feature_engineering.py          # Vectorizer comparison utilities
│   ├── eda.py                          # EDA plotting functions
│   ├── deep_learning.py                # LSTM model (optional)
│   ├── streamlit_app.py                # 🚀 Main Streamlit UI (4-tab premium app)
│   ├── run_preprocessing.py            # Run preprocessing pipeline
│   ├── run_training.py                 # Run training pipeline
│   ├── run_evaluation.py               # Run model evaluation
│   ├── run_eda.py                      # Run EDA pipeline
│   ├── run_feature_engineering.py      # Run feature engineering comparison
│   └── run_lstm.py                     # Run LSTM training
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone / navigate to the project
cd "Gender_detection using text & classification"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK resources (done automatically by preprocessing)
```

### `requirements.txt`

```
pandas
numpy
scikit-learn
matplotlib
seaborn
nltk
wordcloud
tensorflow
keras
xgboost
streamlit
joblib
requests
```

---

## 🚀 Quick Start

### Step 1 — Preprocess the data
```bash
python src/run_preprocessing.py
```
This cleans the raw CSV, combines `name + text` into a single `clean_text` feature, and saves to `data/processed/`.

### Step 2 — Train the models
```bash
python src/run_training.py
```
Trains **3 classifiers**, auto-selects the best by macro F1, and saves:
- Individual model files to `models/`
- `models/metrics.json` with per-model scores

### Step 3 — Launch the Streamlit app
```bash
streamlit run src/streamlit_app.py
```
Opens at **[http://localhost:8501](http://localhost:8501)**

---

## 🧪 Other Commands

```bash
# Run EDA and save plots
python src/run_eda.py

# Compare CountVectorizer vs TF-IDF
python src/run_feature_engineering.py

# Evaluate saved model
python src/run_evaluation.py

# Predict a single text from CLI
python src/predict.py "Sneha loves yoga and cooking"

# Train LSTM model (requires TensorFlow)
python src/run_lstm.py
```

---

## 🤖 Model Architecture

### Feature Extraction — FeatureUnion
The key innovation is combining **two types of TF-IDF**:

| Vectorizer | Type | Captures |
|------------|------|----------|
| `TfidfVectorizer(analyzer='word', ngram_range=(1,3))` | Word n-grams | Bio/description patterns |
| `TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5))` | Character n-grams | Name-level patterns (endings like `-ha`, `-ya` → Female; `-ul`, `-an` → Male) |

This is why the model correctly handles **name-only inputs** like `"Sneha"` or `"Rahul"`.

### Models Trained

| Model | Vectorizer | Accuracy | F1 Score |
|-------|-----------|----------|----------|
| **Complement Naive Bayes** 🥇 | Word + Char TF-IDF | **91.2%** | **91.2%** |
| Logistic Regression | Word + Char TF-IDF | 89.5% | 89.4% |
| Gradient Boosting | Word TF-IDF | 70.2% | 69.8% |

---

## 📊 Data

### Dataset (`data/raw/gender_text.csv`)
**350+ samples** with balanced Male/Female labels across diverse cultures:

| Region | Example Names |
|--------|--------------|
| 🇮🇳 Indian | Sneha, Anjali, Kavya, Priya, Divya, Rahul, Arjun, Karthik |
| 🇬🇧 Western | Alice, Emma, Charlotte, James, Oliver, George |
| 🇸🇦 Arabic | Ayesha, Fatima, Layla, Ahmed, Omar, Hassan |
| 🇷🇺 Russian | Elena, Irina, Natasha, Ivan, Dmitri, Alexei |
| 🇯🇵 Japanese | Yuki, Sakura, Hana, Kenji, Hiroshi, Ryu |
| 🇳🇬 African | Adaeze, Chioma, Ngozi, Emeka, Kofi, Kwame |
| 🇧🇷 Brazilian | Camila, Gabriela, Beatriz, Lucas, Rafael, Thiago |
| 🇮🇹 Italian | Chiara, Giulia, Martina, Marco, Luca, Matteo |
| 🇹🇷 Turkish | Zeynep, Elif, Selin, Mehmet, Burak, Mert |

### CSV Format
```csv
name,gender,text
Sneha,Female,loves dance and classical music enthusiast
Rahul,Male,cricket fan and mechanical engineer
Alice,Female,loves travel and coffee
```

---

## 🔄 Preprocessing Pipeline

1. **Load** raw CSV from `data/raw/`
2. **Standardize labels** → consistent `Male` / `Female` casing
3. **Combine features**: `name + text` → single input string
4. **Clean text**: lowercase → remove URLs/mentions → strip punctuation → remove stopwords → lemmatize
5. **Save** cleaned DataFrame to `data/processed/`
6. **Split** into 80% train / 20% test (stratified)

---

## 📁 Data Flow

```
data/raw/gender_text.csv
        │
        ▼ run_preprocessing.py
data/processed/gender_text_processed.csv
        │
        ▼ run_training.py
models/gender_detector.joblib   ←── best model (auto-selected)
models/gender_detector_lr.joblib
models/gender_detector_nb.joblib
models/gender_detector_rf.joblib
models/metrics.json
        │
        ▼ streamlit run src/streamlit_app.py
http://localhost:8501  ←── live 4-tab UI
```

---

## 🔍 EDA Outputs

Running `python src/run_eda.py` generates:
- `eda_gender_distribution.png` — bar chart of Male vs Female counts
- `eda_top_words.png` — top 20 most frequent words in the dataset
- `eda_wordcloud.png` — word cloud from all cleaned text

These are also viewable **live inside the app** in the 🔍 EDA tab.

---

## 📝 Notes

- The **LSTM model** (`src/deep_learning.py`) is available but requires TensorFlow and works best with larger datasets (10k+ samples).
- All models are saved with **`joblib`** for fast load times in the Streamlit app.
- The best model is **automatically selected** by macro F1 score after every training run.
- Re-running `python src/run_training.py` will retrain all models and update `metrics.json`.
