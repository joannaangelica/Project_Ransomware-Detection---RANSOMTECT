"""Membaca dan membersihkan dataset."""
import numpy as np
import pandas as pd

import config


def load_data(path=config.DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. Unduh Final_Dataset_without_duplicate.csv "
            "dari Zenodo lalu letakkan di folder data/."
        )
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    return df


def find_label_col(df):
    """Cari kolom label. Jika ada beberapa kandidat, pilih yang punya 2 nilai unik (biner)."""
    if config.LABEL_COL:
        return config.LABEL_COL
    found = [c for c in df.columns if c.lower() in config.LABEL_CANDIDATES]
    if not found:
        raise ValueError(f"Kolom label tidak ketemu. Kolom yang ada: {list(df.columns)}. "
                         "Isi config.LABEL_COL secara manual.")
    biner = [c for c in found if df[c].nunique() == 2]
    return (biner or found)[0]


def to_binary(series):
    """0 = aman, 1 = ancaman."""
    if pd.api.types.is_numeric_dtype(series):
        return (series != 0).astype(int)  # asumsi: 0 = aman. Cek hasilnya di output train.py
    teks = series.astype(str).str.strip().str.lower()
    aman = teks.apply(lambda s: any(k in s for k in config.BENIGN_KEYWORDS))
    return (~aman).astype(int)


def clean_data(df):
    """Kembalikan (X, y, info). info berisi catatan pembersihan untuk laporan."""
    info = {"jumlah_awal": int(len(df)), "jumlah_kolom_awal": int(df.shape[1])}

    label_col = find_label_col(df)
    info["kolom_label"] = label_col

    # 1. Pisahkan fitur dari label / kolom identitas
    bukan_fitur = [c for c in df.columns
                   if c.lower() in config.NON_FEATURE_COLS or c.lower().startswith("unnamed")]
    fitur = [c for c in df.columns
             if c not in bukan_fitur and pd.api.types.is_numeric_dtype(df[c])]

    data = df[fitur].replace([np.inf, -np.inf], np.nan).copy()
    data["label"] = to_binary(df[label_col])

    # Bukti pemetaan label (untuk dicek manual)
    peta = pd.DataFrame({"asli": df[label_col].astype(str), "biner": data["label"]})
    info["contoh_label_aman"] = sorted(peta[peta.biner == 0]["asli"].unique())[:5]
    info["contoh_label_ancaman"] = sorted(peta[peta.biner == 1]["asli"].unique())[:5]

    # 2. Data kosong
    info["nilai_kosong"] = int(data[fitur].isna().sum().sum())

    # 3. Duplikasi: baris identik dibuang, lalu baris dengan fitur sama tapi label beda (konflik) dibuang
    n = len(data)
    data = data.drop_duplicates()
    info["duplikat_dihapus"] = int(n - len(data))
    konflik = data.duplicated(subset=fitur, keep=False)
    info["konflik_label_dihapus"] = int(konflik.sum())
    data = data[~konflik]

    # 4. Fitur konstan (nilainya sama semua) tidak informatif
    konstan = [c for c in fitur if data[c].nunique(dropna=True) <= 1]
    fitur = [c for c in fitur if c not in konstan]
    info["fitur_konstan_dibuang"] = konstan

    info["jumlah_akhir"] = int(len(data))
    info["jumlah_fitur"] = len(fitur)
    info["distribusi_kelas"] = {config.CLASS_NAMES[k]: int(v)
                                for k, v in data["label"].value_counts().items()}

    data = data.reset_index(drop=True)
    return data[fitur], data["label"], info
