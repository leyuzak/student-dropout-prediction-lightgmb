import json
import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb
from pathlib import Path

# -----------------------------
# Config
# -----------------------------
st.set_page_config(
    page_title="Student Status Prediction",
    page_icon="🎓",
    layout="centered"
)

MODEL_PATH = Path("lgbm_model.txt")
META_PATH = Path("meta.json")

# -----------------------------
# Load model & metadata
# -----------------------------
@st.cache_resource
def load_model():
    return lgb.Booster(model_file=str(MODEL_PATH))


@st.cache_data
def load_meta():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


model = load_model()
meta = load_meta()

# -----------------------------
# Feature handling
# -----------------------------
# meta.json içinde yaygın isimleri deniyoruz
FEATURE_KEYS = ["features", "feature_names", "columns"]

feature_names = None
for k in FEATURE_KEYS:
    if k in meta:
        feature_names = meta[k]
        break

if feature_names is None:
    st.error("meta.json içinde feature listesi bulunamadı.")
    st.stop()

# -----------------------------
# UI
# -----------------------------
st.title("🎓 Student Status Prediction")
st.write("LightGBM modeli ile öğrencinin durumunu tahmin eder.")

st.subheader("Girdi Değerleri")

input_data = {}
for feature in feature_names:
    input_data[feature] = st.number_input(
        label=feature,
        value=0.0,
        step=1.0
    )

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Tahmin Et"):
    try:
        df = pd.DataFrame([input_data])

        preds = model.predict(df)

        st.subheader("📊 Sonuç")

        # Binary classification
        if preds.ndim == 1:
            prob = float(preds[0])
            label = int(prob >= 0.5)

            st.metric("Tahmin", label)
            st.progress(prob)
            st.write(f"📈 Olasılık: **{prob:.4f}**")

        # Multiclass
        else:
            class_id = int(np.argmax(preds))
            confidence = float(np.max(preds))

            st.metric("Tahmin Sınıfı", class_id)
            st.progress(confidence)
            st.write(f"📈 Güven: **{confidence:.4f}**")

    except Exception as e:
        st.error(f"Hata oluştu: {e}")
