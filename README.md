# RANSOMTECT (Ransomware Detection)

Group 3:
38250017  Joanna Angelica Widjaja
38250020  Arron Lieganda

Project UAS Keamanan Data. Dataset: Zenodo Ransomware Dataset 2024
(https://zenodo.org/records/13890887), file `Final_Dataset_without_duplicate.csv`.

Proyek ini mengembangkan aplikasi berbasis web menggunakan Streamlit yang memanfaatkan Machine Learning untuk mempelajari pola data dan membedakan secara akurat antara sampel yang aman (benign) dan sampel berbahaya (ransomware).

## Struktur
```
| File | Fungsi |
| `config.py` | Semua pengaturan (path, split, label) |
| `data_utils.py` | Muat data, cek kosong/duplikat, buat label biner |
| `reporting.py` | Grafik EDA dan evaluasi |
| `train.py` | EDA, split, validasi silang, evaluasi, simpan model |
| `predict.py` | Validasi input, prediksi, penjelasan, saran (dipakai app dan uji) |
| `app.py` | Aplikasi Streamlit |
| `uji_fungsi.py` | Tabel uji fungsi untuk laporan |
```

## Cara menjalankan
```
1. Unduh dan extract folder proyek, lalu buka terminal di dalam folder itu (pastikan file app.py terlihat).
2. Letakkan Final_Dataset_without_duplicate.csv di folder data/.
3. Jalankan pip install -r requirements.txt. (install seluruh library yang diperlukan)
4. Jalankan python train.py untuk melatih model.
5. Jalankan python uji_fungsi.py untuk pengujian fungsi.
6. Jalankan streamlit run app.py, lalu buka alamat yang tampil di browser.
```
