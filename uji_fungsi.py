"""Uji fungsi aplikasi (10 sampel valid + input tidak valid).
Jalankan:  python uji_fungsi.py   -> hasil tersimpan di reports/ sebagai tabel untuk laporan.
"""
import numpy as np
import pandas as pd

import config
from predict import load_artifacts, predict_df, validate_input


def uji_sampel_valid(model, meta):
    contoh = pd.read_csv(config.SAMPLE_PATH)
    # 5 sampel aman + 5 sampel ancaman
    pilih = pd.concat([contoh[contoh.label_asli == k].sample(5, random_state=1) for k in (0, 1)])
    baris = []
    for no, (idx, r) in enumerate(pilih.iterrows(), start=1):
        X, errors = validate_input(pd.DataFrame([r.drop("label_asli")]), meta)
        hasil = predict_df(X, model).iloc[0]
        harapan = config.CLASS_NAMES[int(r["label_asli"])]
        baris.append({"No": no, "Input": f"Baris {idx} data uji", "Hasil diharapkan": harapan,
                      "Hasil aktual": hasil["prediksi"],
                      "Probabilitas ancaman": hasil["probabilitas_ancaman"],
                      "Status": "Sesuai" if hasil["prediksi"] == harapan else "Tidak sesuai"})
    return pd.DataFrame(baris)


def uji_input_tidak_valid(meta):
    contoh = pd.read_csv(config.SAMPLE_PATH).drop(columns="label_asli")
    satu = contoh.iloc[[0]].copy()
    f0 = meta["feature_cols"][0]

    kasus = {
        "Data kosong": pd.DataFrame(),
        "Kolom fitur hilang": satu.drop(columns=[f0]),
        "Nilai teks pada kolom angka": satu.astype(object).assign(**{f0: "abc"}),
        "Nilai kosong (NaN)": satu.assign(**{f0: np.nan}),
        "Nilai tak hingga (inf)": satu.assign(**{f0: np.inf}),
    }
    non_negatif = [c for c in meta["feature_cols"] if meta["train_min"][c] >= 0]
    if non_negatif:
        kasus["Nilai negatif"] = satu.assign(**{non_negatif[0]: -5})

    baris = []
    for no, (nama, df) in enumerate(kasus.items(), start=1):
        _, errors = validate_input(df, meta)
        baris.append({"No": no, "Kasus": nama, "Hasil diharapkan": "Ditolak dengan pesan error",
                      "Hasil aktual": "Ditolak: " + errors[0] if errors else "Diterima (BUG)",
                      "Status": "Sesuai" if errors else "Tidak sesuai"})
    return pd.DataFrame(baris)


if __name__ == "__main__":
    model, meta = load_artifacts()
    valid = uji_sampel_valid(model, meta)
    tidak_valid = uji_input_tidak_valid(meta)
    print("\n=== Uji sampel valid ===\n", valid.to_string(index=False))
    print("\n=== Uji input tidak valid ===\n", tidak_valid.to_string(index=False))
    valid.to_csv(config.REPORT_DIR / "uji_fungsi_valid.csv", index=False)
    tidak_valid.to_csv(config.REPORT_DIR / "uji_fungsi_tidak_valid.csv", index=False)
