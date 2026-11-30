"""Pengaturan terpusat. Kalau ada yang perlu disesuaikan, cukup ubah di file ini."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Lokasi file ---
DATA_PATH = BASE_DIR / "data" / "Final_Dataset_without_duplicate.csv"
MODEL_DIR = BASE_DIR / "model"
REPORT_DIR = BASE_DIR / "reports"
MODEL_PATH = MODEL_DIR / "model_ransomware.joblib"
META_PATH = MODEL_DIR / "metadata.json"
SAMPLE_PATH = MODEL_DIR / "contoh_data_uji.csv"

# --- Pengaturan eksperimen ---
RANDOM_STATE = 42
TEST_SIZE = 0.2          # 80% data latih, 20% data uji
CV_FOLDS = 5             # validasi silang hanya pada data latih
THRESHOLD_DEFAULT = 0.5  # batas probabilitas untuk dianggap "ancaman"

# --- Kolom label ---
# Biarkan None agar dideteksi otomatis. Jika salah deteksi, isi manual,
# misalnya LABEL_COL = "Category"
LABEL_COL = None
LABEL_CANDIDATES = ["category", "class", "label"]

# Kolom yang BUKAN fitur (label lain / identitas). Dibuang agar tidak terjadi kebocoran data.
NON_FEATURE_COLS = {"category", "class", "label", "family", "type", "id", "index",
                    "name", "hash", "md5", "sha256", "filename"}

# Nilai label yang berarti "aman". Selain itu dianggap ancaman.
BENIGN_KEYWORDS = ["benign", "normal", "legitimate", "goodware", "clean"]

CLASS_NAMES = {0: "Aman (Benign)", 1: "Ancaman (Malware/Ransomware)"}
