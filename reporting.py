"""Membuat grafik untuk laporan (disimpan di folder reports/)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

import config


def _simpan(fig, nama):
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / nama, dpi=150)
    plt.close(fig)


def plot_distribusi_kelas(y):
    hitung = y.map(config.CLASS_NAMES).value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    hitung.plot.bar(ax=ax, color=["#4c9f70", "#d1495b"][: len(hitung)])
    ax.set_title("Distribusi Kelas")
    ax.set_ylabel("Jumlah sampel")
    ax.tick_params(axis="x", rotation=0)
    _simpan(fig, "eda_distribusi_kelas.png")


def plot_korelasi_teratas(X, y, top=15):
    korelasi = X.corrwith(y).abs().sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7, 5))
    korelasi[::-1].plot.barh(ax=ax, color="#3d5a80")
    ax.set_title(f"{top} Fitur dengan Korelasi Tertinggi terhadap Label")
    ax.set_xlabel("|Korelasi|")
    _simpan(fig, "eda_korelasi_fitur.png")


def plot_confusion_matrix(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Aman", "Ancaman"], cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix (Data Uji)")
    _simpan(fig, "confusion_matrix.png")


def plot_importance(importance, top=15):
    fig, ax = plt.subplots(figsize=(7, 5))
    importance.head(top)[::-1].plot.barh(ax=ax, color="#ee6c4d")
    ax.set_title(f"{top} Fitur Terpenting Model")
    _simpan(fig, "fitur_terpenting.png")
