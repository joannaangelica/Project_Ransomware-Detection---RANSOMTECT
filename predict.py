"""Logika prediksi yang dipakai bersama oleh aplikasi dan uji fungsi (supaya preprocessing konsisten)."""
import json

import joblib
import numpy as np
import pandas as pd

import config


def load_artifacts():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Model belum ada. Jalankan dulu:  python train.py")
    model = joblib.load(config.MODEL_PATH)
    meta = json.loads(config.META_PATH.read_text(encoding="utf-8"))
    return model, meta


def validate_input(df, meta):
    """Kembalikan (X_bersih, daftar_error). Jika ada error, X_bersih = None."""
    if df is None or df.empty:
        return None, ["Data kosong. Isi minimal satu baris."]

    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    fitur = meta["feature_cols"]

    hilang = [c for c in fitur if c not in df.columns]
    if hilang:
        return None, [f"{len(hilang)} kolom wajib tidak ada, contoh: {hilang[:5]}"]

    X = df[fitur]
    angka = X.apply(pd.to_numeric, errors="coerce")
    errors = []
    if (angka.isna() & X.notna()).any().any():
        errors.append("Ada nilai non-angka (teks) pada kolom fitur.")
    if X.isna().any().any():
        errors.append("Ada nilai kosong pada kolom fitur.")
    if np.isinf(angka.fillna(0)).any().any():
        errors.append("Ada nilai tak hingga (inf).")
    for c in fitur:
        if meta["train_min"][c] >= 0 and (angka[c] < 0).any():
            errors.append(f"Kolom '{c}' tidak boleh negatif (data latih tidak punya nilai negatif).")
            break
    return (None, errors) if errors else (angka, [])


def predict_df(X, model, threshold=config.THRESHOLD_DEFAULT):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return pd.DataFrame({
        "prediksi": [config.CLASS_NAMES[p] for p in pred],
        "probabilitas_ancaman": proba.round(4),
        "kode": pred,
    }, index=X.index)


def explain(row, meta, top_n=5):
    """Bandingkan nilai input dengan median data aman vs data ancaman pada fitur terpenting."""
    baris = []
    for f in meta["top_features"][:top_n]:
        v, a, t = float(row[f]), meta["median_aman"][f], meta["median_ancaman"][f]
        baris.append({"fitur": f, "nilai input": v, "median data aman": a,
                      "median data ancaman": t,
                      "lebih mirip": "ancaman" if abs(v - t) < abs(v - a) else "aman"})
    return pd.DataFrame(baris)


def advice(kode, proba):
    if kode == 1:
        langkah = [
            "Isolasi perangkat dari jaringan (cabut LAN / matikan Wi-Fi).",
            "Jangan membuka atau menjalankan berkas mencurigakan; hentikan proses terkait.",
            "Lakukan pemindaian dengan antivirus/EDR dan lapor ke tim keamanan.",
            "Pastikan backup offline masih aman; jangan bayar tebusan.",
        ]
        if proba < 0.7:
            langkah.append("Keyakinan model sedang, verifikasi manual sebelum tindakan besar.")
        return langkah
    return [
        "Tidak terdeteksi ancaman, tetapi model tidak 100% akurat.",
        "Tetap jaga pembaruan sistem, antivirus, dan backup rutin.",
        "Jika ada gejala aneh (file terenkripsi, ekstensi berubah), periksa manual.",
    ]
