# app_predict.py
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kualitas Air", page_icon="💧", layout="wide")

# ====== Konfigurasi ======
DEFAULT_ARTIFACT = os.environ.get(
    "MODEL_ARTIFACT",
    "models/random_forest_smote_tomek.joblib"  # ganti jika run lokal
)

@st.cache_resource
def load_artifact(path):
    art = joblib.load(path)
    pipe     = art["pipeline"]
    features = art["features"]
    classes  = art["classes_"]
    # ambil median training dari imputer di dalam pipeline
    pre_num = pipe.named_steps["pre"].named_transformers_["num"]
    imputer = pre_num.named_steps["imp"]
    medians = {feat: float(med) for feat, med in zip(features, imputer.statistics_)}
    # ambil importance jika ada
    clf = pipe.named_steps.get("clf", None)
    importances = None
    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    return {"pipe": pipe, "features": features, "classes": classes, "medians": medians, "importances": importances}

st.sidebar.header("⚙️ Pengaturan")
artifact_path = st.sidebar.text_input("Path model (.joblib)", value=DEFAULT_ARTIFACT)
btn_reload = st.sidebar.button("🔁 Reload Model")

state = load_artifact(artifact_path)

pipe     = state["pipe"]
features = state["features"]
classes  = state["classes"]
medians  = state["medians"]
importances = state["importances"]

st.title("💧 Prediksi Kualitas Air (DT/RF)")
st.caption("Masukkan parameter kualitas air, lalu klik *Prediksi*. Fitur otomatis disesuaikan dengan artefak model.")

# ====== Panel informasi model ======
colL, colR = st.columns([1,1])
with colL:
    st.markdown("#### Informasi Model")
    st.write(f"- Path artefak: `{artifact_path}`")
    st.write(f"- Jumlah fitur: **{len(features)}**")
    st.write(f"- Kelas: {list(classes)}")

if importances is not None:
    with colR:
        st.markdown("#### Top Feature Importance")
        st.dataframe(importances.head(10).to_frame("importance"))

# ====== Form input ======
st.markdown("---")
st.markdown("### 🧪 Input Parameter")

# Bagi fitur menjadi “inti” (top N importance) dan “lanjutan”
TOP_N = min(12, len(features))
core_feats = (importances.head(TOP_N).index.tolist() if importances is not None else features[:TOP_N])
more_feats = [f for f in features if f not in core_feats]

# Helper buat number_input dengan default median dan batas aman
def number_box(label, default):
    # tentukan range generik (tidak terlalu ketat) agar aman di semua fitur
    # kalau default==0, kasih rentang luas
    base = abs(default) if default != 0 else 1.0
    step = max(base/100, 0.001)
    return st.number_input(label, value=float(default), step=float(step))

# ---- Core section
with st.container():
    st.subheader("Fitur Utama")
    cols = st.columns(3)
    values = {}
    for i, feat in enumerate(core_feats):
        with cols[i % 3]:
            default = medians.get(feat, 0.0)
            values[feat] = number_box(feat, default)

# ---- Advanced section
if more_feats:
    with st.expander(f"Fitur Lanjutan ({len(more_feats)})", expanded=False):
        cols2 = st.columns(3)
        for i, feat in enumerate(more_feats):
            with cols2[i % 3]:
                default = medians.get(feat, 0.0)
                values[feat] = number_box(feat, default)

# Isi nilai median untuk fitur yang tidak muncul (harusnya semua sudah ada)
for f in features:
    if f not in values:
        values[f] = medians.get(f, 0.0)

# ====== Prediksi ======
st.markdown("---")
pred_btn = st.button("🚀 Prediksi Sekarang")

def predict_one(row_dict: dict):
    # urutkan kolom sesuai urutan fitur saat training
    X = pd.DataFrame([row_dict], columns=features)
    yhat = pipe.predict(X)[0]
    proba = None
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        pr = pipe.predict_proba(X)[0]
        proba = {cls: float(p) for cls, p in zip(pipe.named_steps["clf"].classes_, pr)}
    return yhat, proba

if pred_btn:
    yhat, proba = predict_one(values)
    st.success(f"**Prediksi:** {yhat}")
    if proba is not None:
        st.write("**Probabilitas:**")
        st.dataframe(pd.Series(proba, name="probability").sort_values(ascending=False).to_frame())

    # (Opsional) tampilkan nilai input yang dipakai untuk jejak audit
    with st.expander("Lihat nilai yang dikirim ke model (audit)", expanded=False):
        st.dataframe(pd.DataFrame([values], columns=features))
