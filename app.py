"""Dashboard: python -m streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from features import FS, SEG_LEN, denoise, extract
from train import HERE, evaluate

st.set_page_config(page_title="Klasifikasi Sinyal ECG", layout="wide")
NAMA = {"ARR": "aritmia (ARR)", "CHF": "gagal jantung kongestif (CHF)",
        "NSR": "irama sinus normal (NSR)"}


@st.cache_resource(show_spinner="Melatih dan menguji model, sekitar 1 menit...")
def build():
    with np.load(HERE / "signals.npz") as z:
        signals = {int(k): z[k] for k in z.files}
    return evaluate(), signals


r, signals = build()
classes = r["classes"]
st.title("Klasifikasi sinyal ECG")
st.caption("Proyek pembelajaran. Bukan alat diagnosis medis.")
detect, data_tab, model_tab = st.tabs(["Klasifikasi", "Analisis data", "Performa model"])

with detect:
    source = st.radio("Sumber sinyal", ["Pasien uji", "Unggah file .csv"], horizontal=True)
    signal, actual = None, None
    if source == "Pasien uji":
        rec = st.selectbox("Rekaman", r["demo_records"], format_func=lambda i: (
            f"{r['labels'].patient[i]}, rekaman {i + 1}"))
        signal, actual = signals[rec], r["labels"].label[rec]
    else:
        file = st.file_uploader("Angka ECG pada 128 Hz, minimal 10 detik (1.280 angka)", type="csv")
        if file:
            try:
                signal = np.loadtxt(file, delimiter=",").ravel()
                if len(signal) < SEG_LEN or not np.isfinite(signal).all():
                    raise ValueError
            except ValueError:
                signal = None
                st.error("File harus berisi minimal 1.280 angka.")
    if signal is not None:
        clean = denoise(signal)
        X = pd.DataFrame([extract(clean[i:i + SEG_LEN])
                          for i in range(0, len(clean) - SEG_LEN + 1, SEG_LEN)])[r["columns"]]
        proba = r["model"].predict_proba(X).mean(axis=0)
        label = classes[int(proba.argmax())]
        text = f"Kesimpulan: pola sinyal paling mirip **{NAMA[label]}** (skor {proba.max():.0%})."
        if actual:
            text += (f" Sesuai dengan label data ({actual})." if actual == label
                     else f" Tidak sesuai dengan label data ({actual}), artinya model keliru.")
        text += " Diagnosis hanya dapat ditentukan oleh dokter."
        (st.success if label == "NSR" and actual in (None, "NSR") else st.warning)(text)
        n = min(len(signal), SEG_LEN)
        wave = pd.DataFrame({"Waktu (s)": np.arange(n) / FS,
                             "Mentah": signal[:n], "Setelah denoising": clean[:n]})
        st.plotly_chart(px.line(wave, x="Waktu (s)", y=["Mentah", "Setelah denoising"],
                                title="10 detik pertama"))
        st.plotly_chart(px.bar(x=classes, y=proba, title=f"Skor rata-rata dari {len(X)} segmen",
                               labels={"x": "Kelas", "y": "Skor"}))

with data_tab:
    info = r["labels"]
    count = info.groupby("label").agg(Rekaman=("patient", "size"), Pasien=("patient", "nunique"))
    st.dataframe(count)
    df = pd.read_csv(HERE / "features.csv")
    name = st.selectbox("Fitur", r["columns"], index=r["columns"].index("HR_bpm"))
    st.plotly_chart(px.box(df, x="label", y=name, color="label", labels={"label": "Kelas"}))

with model_tab:
    a, b = st.columns(2)
    a.metric("Akurasi per rekaman", f"{r['record_accuracy']:.1%}")
    b.metric("Akurasi per segmen 10 detik", f"{r['segment_accuracy']:.1%}")
    st.info("Diuji dengan 5-fold per pasien. Tiap kelas berasal dari database berbeda, sehingga "
            "model bisa ikut mengenali ciri alat rekam. Belum bisa dipakai secara klinis.")
    for title, key in (("Per rekaman", "record_confusion"), ("Per segmen", "segment_confusion")):
        st.plotly_chart(px.imshow(r[key], x=classes, y=classes, text_auto=True, title=title,
                                  color_continuous_scale="Blues",
                                  labels={"x": "Prediksi", "y": "Aktual"}))
    top = r["importance"]
    st.plotly_chart(px.bar(x=top.values, y=top.index, orientation="h", title="Fitur terpenting",
                           labels={"x": "Importance", "y": "Fitur"}))
