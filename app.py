"""Aplikasi Streamlit.  Jalankan:  streamlit run app.py"""
import pandas as pd
import streamlit as st

import config
from predict import advice, explain, load_artifacts, predict_df, validate_input

st.set_page_config(page_title="Detektor Ransomware", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.stApp { background-color: #E5E7EB; color: #1F2937; }
[data-testid="stSidebar"] { background-color: #D1D5DB; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    model, meta = get_artifacts()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.title("🛡️ RANSOMTECT")
st.subheader("RANSOMWARE DETECTION TECHNOLOGY")
st.caption("Mengklasifikasikan sampel sebagai Aman atau Ancaman dari fitur numerik. "
           "Aplikasi ini hanya membaca angka fitur, tidak menjalankan berkas apa pun.")

# ---------- Sidebar ----------
st.sidebar.header("Pengaturan")
threshold = st.sidebar.slider("Ambang deteksi ancaman", 0.1, 0.9, config.THRESHOLD_DEFAULT, 0.05)
st.sidebar.caption("Ambang lebih rendah = lebih sensitif (False Negative turun, False Positive naik). "
                   "Ambang lebih tinggi = sebaliknya.")


def tampilkan_hasil(X, key):
    """Satu fungsi untuk semua tab, jadi tampilan hasil selalu konsisten."""
    hasil = predict_df(X, model, threshold)
    st.subheader("Hasil prediksi")
    c1, c2 = st.columns(2)
    c1.metric("Terdeteksi ancaman", int((hasil["kode"] == 1).sum()))
    c2.metric("Aman", int((hasil["kode"] == 0).sum()))
    st.dataframe(hasil.drop(columns="kode"))

    idx = 0
    if len(hasil) > 1:
        idx = st.selectbox("Lihat penjelasan untuk baris ke-", list(range(len(hasil))), key=key)
    kode, proba = int(hasil["kode"].iloc[idx]), float(hasil["probabilitas_ancaman"].iloc[idx])

    st.subheader("Penjelasan dan saran")
    if kode == 1:
        st.error(f"ANCAMAN terdeteksi (probabilitas {proba:.1%})")
    else:
        st.success(f"Aman (probabilitas ancaman {proba:.1%})")
    st.markdown("**Fitur terpenting: nilai input dibanding median data aman vs ancaman**")
    st.dataframe(explain(X.iloc[idx], meta))
    st.caption("Penjelasan ini perbandingan sederhana, bukan bukti sebab-akibat.")
    st.markdown("**Saran tindakan**")
    for s in advice(kode, proba):
        st.markdown(f"- {s}")
    return hasil


tab1, tab2, tab3, tab4 = st.tabs(["📄 Unggah CSV", "✍️ Input Manual", "🧪 Contoh Data Uji", "📊 Tentang Model"])

# ---------- Tab 1: upload CSV ----------
with tab1:
    st.write(f"Unggah CSV yang berisi **{len(meta['feature_cols'])} kolom fitur** sesuai dataset.")
    file = st.file_uploader("File CSV", type=["csv"])
    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception:
            st.error("File tidak bisa dibaca sebagai CSV.")
            df = None
        if df is not None:
            X, errors = validate_input(df, meta)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                hasil = tampilkan_hasil(X, key="csv")
                st.download_button("Unduh hasil (CSV)", hasil.to_csv().encode("utf-8"),
                                   "hasil_prediksi.csv", "text/csv")

# ---------- Tab 2: input manual ----------
with tab2:
    st.write("Isi fitur terpenting. Fitur lainnya diisi nilai tengah (median) data latih.")
    st.warning("Karena fitur lain diisi otomatis, hasil mode ini kurang akurat dibanding CSV lengkap.")
    nilai = dict(meta["median_all"])
    kolom = st.columns(2)
    for i, f in enumerate(meta["top_features"]):
        nilai[f] = kolom[i % 2].number_input(f, value=float(meta["median_all"][f]),
                                              key=f"man_{f}")
    if st.button("Prediksi"):
        X, errors = validate_input(pd.DataFrame([nilai]), meta)
        if errors:
            for e in errors:
                st.error(e)
        else:
            tampilkan_hasil(X, key="manual")

# ---------- Tab 3: contoh data uji ----------
with tab3:
    if not config.SAMPLE_PATH.exists():
        st.info("Contoh data belum ada. Jalankan python train.py.")
    else:
        contoh = pd.read_csv(config.SAMPLE_PATH)
        pilihan = st.selectbox("Pilih sampel dari data uji", contoh.index.tolist())
        asli = config.CLASS_NAMES[int(contoh.loc[pilihan, "label_asli"])]
        st.write(f"Label sebenarnya: **{asli}**")
        X, errors = validate_input(contoh.loc[[pilihan]].drop(columns="label_asli"), meta)
        if errors:
            for e in errors:
                st.error(e)
        else:
            tampilkan_hasil(X, key="contoh")

# ---------- Tab 4: tentang model ----------
with tab4:
    m = meta["metrics_test"]
    st.write(f"Model: **{meta['model_name']}** (dipilih dengan validasi silang pada data latih)")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{m['accuracy']:.4f}")
    b.metric("Precision", f"{m['precision']:.4f}")
    c.metric("Recall", f"{m['recall']:.4f}")
    d.metric("F1-score", f"{m['f1']:.4f}")
    st.write(f"False Positive: **{m['FP']}** (file aman dianggap ancaman, pengguna terganggu). "
             f"False Negative: **{m['FN']}** (ancaman lolos, risiko lebih besar).")
    for gambar in ["confusion_matrix.png", "fitur_terpenting.png", "eda_distribusi_kelas.png"]:
        path = config.REPORT_DIR / gambar
        if path.exists():
            st.image(str(path))
    st.markdown("**Keterbatasan**")
    st.markdown("- Model hanya mengenali pola dari dataset ini; varian ransomware baru bisa lolos.\n"
                "- Skor tinggi pada dataset bisa terlalu optimis dibanding kondisi nyata.\n"
                "- Input harus berupa fitur numerik dengan format sama seperti dataset.")
