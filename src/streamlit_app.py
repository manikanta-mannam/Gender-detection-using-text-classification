"""Gender Detection from Text — Streamlit Application (4-tab premium UI)."""
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

from src.batch_predict import predict_batch
from src.config import BEST_MODEL_PATH, METRICS_PATH, PROCESSED_DATA_PATH
from src.metrics_utils import load_metrics
from src.model_utils import load_pipeline_model

# ─────────────────────────────── Page config ──────────────────────────────── #

st.set_page_config(
    page_title="GenderLens · AI Gender Detection",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────── Custom CSS ───────────────────────────────── #

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* ── gradient hero header ── */
  .hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
  }
  .hero h1 {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #e94560, #a855f7, #3b82f6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.4rem;
  }
  .hero p { color: #94a3b8; font-size: 1.05rem; margin: 0; }

  /* ── prediction result cards ── */
  .result-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-top: 1.2rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
  }
  .gender-badge {
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
  }
  .male-color   { color: #60a5fa; }
  .female-color { color: #f472b6; }
  .conf-label { color: #94a3b8; font-size: 0.9rem; margin-bottom: 0.4rem; }

  /* ── metric cards ── */
  .metric-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.25);
  }
  .metric-card .metric-val {
    font-size: 2rem;
    font-weight: 700;
    color: #a78bfa;
  }
  .metric-card .metric-name { color: #94a3b8; font-size: 0.85rem; margin-top: 0.2rem; }

  /* ── tab styling ── */
  .stTabs [data-baseweb="tab-list"] { gap: 12px; }
  .stTabs [data-baseweb="tab"] {
    background: #1e293b;
    border-radius: 10px;
    padding: 10px 24px;
    color: #94a3b8;
    font-weight: 500;
    border: 1px solid #334155;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: #fff !important;
    border: none !important;
  }

  /* ── buttons ── */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2.2rem;
    font-weight: 600;
    font-size: 1rem;
    transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.88; }

  /* ── textarea ── */
  .stTextArea textarea {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    font-size: 1rem;
  }

  /* ── section divider ── */
  .section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 0.8rem;
    border-left: 4px solid #7c3aed;
    padding-left: 0.8rem;
  }

  /* hide default streamlit chrome */
  #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────── Hero header ──────────────────────────────── #

st.markdown("""
<div class="hero">
  <h1>🔮 GenderLens</h1>
  <p>AI-powered gender detection from text — powered by TF-IDF + ensemble classifiers</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────── Tabs ─────────────────────────────────────── #

tab_predict, tab_batch, tab_perf, tab_eda = st.tabs([
    "🔮 Predict",
    "📊 Batch Upload",
    "📈 Model Performance",
    "🔍 EDA",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.markdown('<div class="section-title">Single Text Prediction</div>', unsafe_allow_html=True)
    st.write("Enter a **name**, **username**, **bio**, or any combination — the model predicts the most likely gender.")

    text_input = st.text_area(
        "Text input",
        placeholder="e.g.  'Sneha'  or  'Sneha loves yoga and cooking'  or  'basketball player and gamer'",
        height=130,
        key="single_text_input",
    )


    predict_btn = st.button("Predict Gender", key="predict_btn")

    if predict_btn:
        if not text_input.strip():
            st.warning("⚠️ Please enter some text before predicting.")
        else:
            model_path = Path(BEST_MODEL_PATH)
            if not model_path.exists():
                st.error(
                    "❌ Model not found. Run the training pipeline first:\n"
                    "```\npython src/run_preprocessing.py\npython src/run_training.py\n```"
                )
            else:
                try:
                    model = load_pipeline_model(model_path)
                    prediction = model.predict([text_input.strip()])[0]

                    # Confidence probability
                    try:
                        proba = model.predict_proba([text_input.strip()])[0]
                        classes = list(model.classes_)
                        confidence = proba[classes.index(prediction)]
                    except Exception:
                        confidence = None

                    is_male = prediction.lower() == "male"
                    emoji = "🚹" if is_male else "🚺"
                    color_cls = "male-color" if is_male else "female-color"
                    bar_color = "#60a5fa" if is_male else "#f472b6"

                    # ── Gender badge card ──────────────────────────────────────
                    st.markdown(
                        f'<div class="result-card">'
                        f'<div class="gender-badge {color_cls}">{emoji} {prediction}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # ── Confidence bar (native Streamlit — no nested HTML) ─────
                    if confidence is not None:
                        pct = int(confidence * 100)
                        st.markdown(
                            f"<p style='color:#94a3b8;font-size:0.9rem;"
                            f"margin-top:1rem;margin-bottom:0.3rem;'>"
                            f"Confidence</p>",
                            unsafe_allow_html=True,
                        )
                        st.progress(confidence)
                        st.markdown(
                            f"<p style='color:{bar_color};font-weight:700;"
                            f"font-size:1.25rem;margin-top:0.2rem;'>{pct}%</p>",
                            unsafe_allow_html=True,
                        )

                except Exception as exc:
                    st.error(f"❌ Prediction failed: {exc}")



# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Upload
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown('<div class="section-title">Batch CSV Prediction</div>', unsafe_allow_html=True)
    st.write(
        "Upload a CSV file with a **`text`** column. "
        "The model will predict gender for every row and let you download the results."
    )

    sample_df = pd.DataFrame({
        "text": [
            "loves cooking and gardening",
            "basketball player and gaming enthusiast",
            "yoga instructor and meditation teacher",
        ]
    })
    csv_sample = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download sample CSV",
        data=csv_sample,
        file_name="sample_input.csv",
        mime="text/csv",
        key="sample_csv_btn",
    )

    uploaded = st.file_uploader("Upload your CSV", type=["csv"], key="batch_uploader")

    if uploaded:
        try:
            input_df = pd.read_csv(uploaded)
            if "text" not in input_df.columns:
                st.error("❌ CSV must contain a column named **`text`**.")
            else:
                model_path = Path(BEST_MODEL_PATH)
                if not model_path.exists():
                    st.error("❌ Model not found. Train first using `python src/run_training.py`.")
                else:
                    with st.spinner("Running predictions…"):
                        result_df = predict_batch(input_df, text_column="text", model_path=model_path)

                    st.success(f"✅ Predicted {len(result_df)} rows.")
                    st.dataframe(result_df, use_container_width=True)

                    csv_out = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download predictions CSV",
                        data=csv_out,
                        file_name="gender_predictions.csv",
                        mime="text/csv",
                        key="download_predictions_btn",
                    )
        except Exception as exc:
            st.error(f"❌ Error processing file: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
with tab_perf:
    st.markdown('<div class="section-title">Model Performance Comparison</div>', unsafe_allow_html=True)

    metrics = load_metrics(METRICS_PATH)

    if not metrics:
        st.info(
            "ℹ️ No metrics found yet. Run the training pipeline to generate them:\n"
            "```\npython src/run_preprocessing.py\npython src/run_training.py\n```"
        )
    else:
        # ── Summary table ──────────────────────────────────────────────────── #
        rows = []
        for model_name, m in metrics.items():
            rows.append({
                "Model":     model_name,
                "Accuracy":  f"{m['accuracy']*100:.1f}%",
                "Precision": f"{m['precision_macro']*100:.1f}%",
                "Recall":    f"{m['recall_macro']*100:.1f}%",
                "F1 Score":  f"{m['f1_macro']*100:.1f}%",
            })
        summary_df = pd.DataFrame(rows)

        # Highlight best F1
        best_f1_idx = max(range(len(rows)), key=lambda i: metrics[rows[i]["Model"]]["f1_macro"])

        st.markdown("#### 📋 Summary")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # ── Bar chart comparison ───────────────────────────────────────────── #
        st.markdown("#### 📊 Metric Comparison Chart")
        model_names = [r["Model"] for r in rows]
        metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
        colors = ["#60a5fa", "#f472b6", "#34d399", "#a78bfa"]

        fig, axes = plt.subplots(1, 4, figsize=(14, 4))
        fig.patch.set_facecolor("#0f172a")
        for ax, key, label, color in zip(axes, metric_keys, metric_labels, colors):
            vals = [metrics[n][key] * 100 for n in model_names]
            bars = ax.bar(model_names, vals, color=color, alpha=0.85, width=0.5)
            ax.set_title(label, color="#e2e8f0", fontsize=11, fontweight="bold")
            ax.set_ylim(0, 105)
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.spines[:].set_color("#334155")
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.1f}%",
                        ha="center", color="#e2e8f0", fontsize=8, fontweight="600")
        plt.tight_layout(pad=2)
        st.pyplot(fig)
        plt.close(fig)

        # ── Per-model metric cards ─────────────────────────────────────────── #
        st.markdown("#### 🏆 Detailed Scores")
        cols = st.columns(len(metrics))
        for col, (model_name, m) in zip(cols, metrics.items()):
            is_best = model_name == list(metrics.keys())[best_f1_idx]
            badge = " 🥇" if is_best else ""
            with col:
                st.markdown(f"**{model_name}{badge}**")
                for label, key in [("Accuracy", "accuracy"), ("Precision", "precision_macro"),
                                    ("Recall", "recall_macro"), ("F1 Score", "f1_macro")]:
                    val = m[key] * 100
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-val">{val:.1f}%</div>'
                        f'<div class="metric-name">{label}</div>'
                        f'</div><br>',
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown('<div class="section-title">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    processed_path = Path(PROCESSED_DATA_PATH)
    if not processed_path.exists():
        st.info(
            "ℹ️ Processed data not found. Run preprocessing first:\n"
            "```\npython src/run_preprocessing.py\n```"
        )
    else:
        df_eda = pd.read_csv(processed_path)

        # ── Dataset overview ──────────────────────────────────────────────── #
        st.markdown("#### 📋 Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Samples", len(df_eda))
        c2.metric("Male", int((df_eda["gender"] == "Male").sum()))
        c3.metric("Female", int((df_eda["gender"] == "Female").sum()))

        # ── Gender distribution ───────────────────────────────────────────── #
        st.markdown("#### ⚖️ Gender Distribution")
        counts = df_eda["gender"].value_counts()
        fig_dist, ax = plt.subplots(figsize=(5, 3))
        fig_dist.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")
        bars = ax.bar(counts.index, counts.values,
                      color=["#60a5fa" if g == "Male" else "#f472b6" for g in counts.index],
                      width=0.4, alpha=0.9)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, str(val),
                    ha="center", color="#e2e8f0", fontweight="bold")
        ax.set_title("Gender Distribution", color="#e2e8f0", fontweight="bold")
        ax.tick_params(colors="#94a3b8")
        ax.spines[:].set_color("#334155")
        ax.set_ylabel("Count", color="#94a3b8")
        plt.tight_layout()
        st.pyplot(fig_dist)
        plt.close(fig_dist)

        # ── Top words ─────────────────────────────────────────────────────── #
        st.markdown("#### 🔤 Top 20 Words in Dataset")
        from collections import Counter
        all_words = " ".join(df_eda["clean_text"].dropna().astype(str)).split()
        top_words = Counter(all_words).most_common(20)
        words, word_counts = zip(*top_words) if top_words else ([], [])
        fig_words, ax2 = plt.subplots(figsize=(8, 5))
        fig_words.patch.set_facecolor("#0f172a")
        ax2.set_facecolor("#1e293b")
        bars2 = ax2.barh(list(words)[::-1], list(word_counts)[::-1], color="#a78bfa", alpha=0.85)
        ax2.set_title("Top 20 Words", color="#e2e8f0", fontweight="bold")
        ax2.tick_params(colors="#94a3b8", labelsize=9)
        ax2.spines[:].set_color("#334155")
        ax2.set_xlabel("Frequency", color="#94a3b8")
        plt.tight_layout()
        st.pyplot(fig_words)
        plt.close(fig_words)

        # ── Word clouds ───────────────────────────────────────────────────── #
        st.markdown("#### ☁️ Word Clouds")
        wc_col1, wc_col2 = st.columns(2)

        for col, gender, bg, cmap_name in [
            (wc_col1, "Male",   "#0f172a", "Blues"),
            (wc_col2, "Female", "#0f172a", "RdPu"),
        ]:
            sub = df_eda[df_eda["gender"] == gender]["clean_text"].dropna().astype(str)
            text_blob = " ".join(sub)
            if text_blob.strip():
                wc = WordCloud(
                    width=600, height=320,
                    background_color=bg,
                    colormap=cmap_name,
                    max_words=100,
                ).generate(text_blob)
                fig_wc, ax_wc = plt.subplots(figsize=(6, 3.2))
                fig_wc.patch.set_facecolor(bg)
                ax_wc.imshow(wc, interpolation="bilinear")
                ax_wc.axis("off")
                ax_wc.set_title(f"{gender} Word Cloud",
                                color="#e2e8f0", fontweight="bold", pad=10)
                plt.tight_layout()
                col.pyplot(fig_wc)
                plt.close(fig_wc)
            else:
                col.info(f"No data for {gender}")

        # ── Sample data ───────────────────────────────────────────────────── #
        st.markdown("#### 📄 Sample Records")
        st.dataframe(
            df_eda.sample(min(15, len(df_eda)), random_state=1).reset_index(drop=True),
            use_container_width=True,
        )
