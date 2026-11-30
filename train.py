"""Jalankan sekali:  python train.py
Alur: muat data -> bersihkan -> EDA -> split -> bandingkan model (CV) -> evaluasi akhir -> simpan.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import reporting
from data_utils import clean_data, load_data


def to_json(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))


def build_candidates():
    """Preprocessing ada DI DALAM pipeline, jadi hanya di-fit pada data latih (tidak bocor ke data uji)."""
    rs = config.RANDOM_STATE
    return {
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             n_jobs=-1, random_state=rs)),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
    }


def main():
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rs = config.RANDOM_STATE

    # 1. Data
    print("1) Memuat dan membersihkan data...")
    X, y, info = clean_data(load_data())
    print(to_json(info))
    (config.REPORT_DIR / "info_data.json").write_text(to_json(info), encoding="utf-8")

    # 2. EDA
    print("2) EDA...")
    X.describe().T.to_csv(config.REPORT_DIR / "statistik_fitur.csv")
    reporting.plot_distribusi_kelas(y)
    reporting.plot_korelasi_teratas(X, y)

    # 3. Pembagian data (stratified = proporsi kelas sama di latih & uji)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=rs)
    print(f"3) Data latih: {len(X_train)}, data uji: {len(X_test)}")

    # 4. Bandingkan model dengan validasi silang (hanya pada data latih)
    print("4) Validasi silang...")
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=rs)
    metrik = ["accuracy", "precision", "recall", "f1"]
    baris = []
    for nama, pipe in build_candidates().items():
        hasil = cross_validate(pipe, X_train, y_train, cv=skf, scoring=metrik)
        baris.append({"model": nama, **{m: hasil[f"test_{m}"].mean() for m in metrik}})
    cv_df = pd.DataFrame(baris).set_index("model")
    cv_df.round(4).to_csv(config.REPORT_DIR / "hasil_validasi_silang.csv")
    print(cv_df.round(4))
    nama_terbaik = cv_df["f1"].idxmax()
    print(f"   Model terpilih: {nama_terbaik}")

    # 5. Latih model terbaik, evaluasi akhir SATU KALI pada data uji
    model = build_candidates()[nama_terbaik]
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= config.THRESHOLD_DEFAULT).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", pos_label=1)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    laporan = classification_report(y_test, y_pred, target_names=["Aman", "Ancaman"], digits=4)
    print("5) Evaluasi data uji:\n", laporan)
    print(f"   TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    (config.REPORT_DIR / "classification_report.txt").write_text(laporan, encoding="utf-8")
    reporting.plot_confusion_matrix(y_test, y_pred)

    # 6. Analisis kesalahan: simpan sampel yang salah diprediksi
    salah = y_test.values != y_pred
    tabel_salah = X_test[salah].copy()
    tabel_salah.insert(0, "jenis_kesalahan",
                       np.where(y_test[salah] == 0, "False Positive", "False Negative"))
    tabel_salah.insert(1, "proba_ancaman", proba[salah].round(4))
    tabel_salah.to_csv(config.REPORT_DIR / "sampel_salah_prediksi.csv")

    # 7. Fitur terpenting
    est = model.named_steps["model"]
    nilai = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_[0])
    importance = pd.Series(nilai, index=X.columns).sort_values(ascending=False)
    reporting.plot_importance(importance)
    top = importance.head(10).index.tolist()

    # 8. Simpan model + metadata (statistik hanya dari data latih)
    joblib.dump(model, config.MODEL_PATH)
    meta = {
        "model_name": nama_terbaik,
        "feature_cols": list(X.columns),
        "top_features": top,
        "median_all": X_train.median().fillna(0).to_dict(),
        "median_aman": X_train[y_train == 0].median().fillna(0)[top].to_dict(),
        "median_ancaman": X_train[y_train == 1].median().fillna(0)[top].to_dict(),
        "train_min": X_train.min().fillna(0).to_dict(),
        "class_names": {str(k): v for k, v in config.CLASS_NAMES.items()},
        "metrics_test": {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
                         "TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "cv": cv_df.round(4).to_dict("index"),
        "info_data": info,
    }
    config.META_PATH.write_text(to_json(meta), encoding="utf-8")

    # 9. Contoh data uji untuk demo aplikasi (100 per kelas)
    bagian = [X_test[y_test == k].sample(min(100, int((y_test == k).sum())), random_state=rs)
              .assign(label_asli=k) for k in (0, 1)]
    pd.concat(bagian).to_csv(config.SAMPLE_PATH, index=False)
    print("Selesai. Model dan laporan tersimpan.")


if __name__ == "__main__":
    main()
