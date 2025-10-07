import streamlit as st
import pandas as pd
from src.data_utils import load_csv_safely, basic_profile
from src.eda_utils import numeric_columns, hist_figure, scatter_figure

st.title("EDA — Exploratory Data Analysis")

uploaded = st.file_uploader("Upload CSV (UTF-8 / Latin-1)", type=["csv"])
if not uploaded:
    st.info("Silakan upload file CSV untuk mulai.")
    st.stop()

df, info = load_csv_safely(uploaded)
st.success(f"Loaded: {info['rows']} rows × {info['cols']} cols | delimiter={info['sep']} | encoding={info['encoding']}")

# Simpan di session agar bisa dipakai halaman lain nantinya
st.session_state["df"] = df

with st.expander("Preview (head)"):
    st.dataframe(df.head(50), use_container_width=True)

with st.expander("Info Kolom & Nulls"):
    prof = basic_profile(df)
    st.json(prof)

num_cols = numeric_columns(df)
if not num_cols:
    st.warning("Tidak ada kolom numerik terdeteksi untuk plot.")
else:
    st.subheader("Histogram cepat")
    sel = st.selectbox("Pilih kolom numerik", num_cols)
    st.plotly_chart(hist_figure(df, sel), use_container_width=True)

    if len(num_cols) >= 2:
        st.subheader("Scatter cepat")
        c1 = st.selectbox("Sumbu X", num_cols, index=0, key="xcol")
        c2 = st.selectbox("Sumbu Y", num_cols, index=1, key="ycol")
        color = st.selectbox("Warna (opsional)", [None] + list(df.columns), index=0)
        st.plotly_chart(
            scatter_figure(df, c1, c2, color if color not in (None, "None") else None),
            use_container_width=True
        )
