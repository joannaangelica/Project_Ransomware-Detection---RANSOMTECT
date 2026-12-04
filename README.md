# RANSOMTECT (Ransomware Detection)
RansomTect merupakan aplikasi berbasis web yang menggunakan Machine Learning untuk mengklasifikasikan sampel data menjadi **Benign (Aman)** atau **Threat (Ancaman)** berdasarkan fitur perilaku program.

Proyek ini dikembangkan menggunakan Python dan Streamlit sebagai bagian dari tugas mata kuliah Keamanan Data, dengan tujuan menerapkan Machine Learning dalam bidang keamanan siber.

## 📌 Tentang Proyek
Ransomware merupakan jenis malware yang mengenkripsi data korban dan meminta tebusan agar data dapat diakses kembali. RansomTect dikembangkan sebagai alat bantu untuk mengidentifikasi potensi ancaman berdasarkan pola perilaku yang dipelajari dari dataset.

### Fitur Aplikasi
```
Deteksi Ransomware    : Mengklasifikasikan sampel menjadi Aman (Benign) atau Ancaman (Threat).
Probabilitas Ancaman  : Menampilkan tingkat probabilitas ancaman berdasarkan hasil prediksi model.
Rekomendasi Tindakan  : Memberikan saran berdasarkan hasil klasifikasi, seperti tetap menjaga keamanan perangkat untuk sampel aman atau melakukan pemeriksaan lebih lanjut untuk sampel terdeteksi sebagai ancaman.
Input Data            : Mendukung pengujian melalui input manual, unggah file CSV, dan data sampel.
Penyesuaian Threshold : Memungkinkan pengguna mengatur batas probabilitas untuk menentukan klasifikasi ancaman.
Validasi Input        : Memeriksa kelengkapan dan validitas data sebelum proses prediksi.
````

## 📊 Dataset
**Ransomware Dataset 2024**
- Sumber    : [Zenodo](https://doi.org/10.5281/zenodo.13890887), file `Final_Dataset_without_duplicate.csv`
- Pembuat   : Amjad Hussain
- Lisensi   : CC BY 4.0
- Jumlah data awal      : 21.752 sampel
- Jumlah data setelah preprocessing : 19.510 sampel
- Fitur yang digunakan  : 17 fitur perilaku numerik
- Kelas klasifikasi     : Benign dan Threat

Dataset melalui proses preprocessing, termasuk penghapusan data duplikat, penanganan data konflik, penghapusan kolom yang tidak relevan, serta pemilihan fitur untuk proses klasifikasi.

## 🤖 Model Machine Learning
Dua algoritma digunakan dan dibandingkan dalam proses pengembangan:

- Logistic Regression
- Random Forest

Random Forest dipilih sebagai model utama berdasarkan hasil evaluasi dan performa validasi silang.

### Hasil Evaluasi Model
| Metrik | Hasil |
|---|---:|
| Accuracy | 99,51% |
| Precision | 99,39% |
| Recall | 99,72% |
| F1-Score | 99,55% |

Evaluasi dilakukan menggunakan data uji terpisah sebanyak 3.902 sampel.

## 🛠️ Teknologi yang Digunakan
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## 📁 Struktur Proyek
```
RansomTect/
├── data/
│   └── Final_Dataset_without_duplicate.csv
├── model/
│   ├── contoh_data_uji.csv
│   ├── metadata.json
│   └── model_ransomware.joblib
├── reports/
├── .gitignore
├── README.md
├── app.py
├── cek_kolom.py
├── config.py
├── data_utils.py
├── predict.py
├── reporting.py
├── requirements.txt
├── train.py
└── uji_fungsi.py
```

## 🚀 Cara Menjalankan Aplikasi
```
1. Unduh dan extract folder proyek, lalu buka terminal di dalam folder itu (pastikan file app.py terlihat).
2. Letakkan Final_Dataset_without_duplicate.csv di folder data/.
3. Jalankan pip install -r requirements.txt. (install seluruh library yang diperlukan)
4. Jalankan python train.py untuk melatih model.
5. Jalankan python uji_fungsi.py untuk pengujian fungsi.
6. Jalankan streamlit run app.py, lalu buka alamat yang tampil di browser.
```

## ⚠️ Keterbatasan
- Menggunakan dataset publik yang belum tentu sepenuhnya merepresentasikan kondisi nyata.
- Belum diuji menggunakan file atau serangan ransomware nyata.
- Prediksi terbatas pada pola yang telah dipelajari model.
- Model sangat bergantung pada fitur `processes_malicious`.
- Aplikasi belum melakukan ekstraksi fitur perilaku secara otomatis dari file.

## 🔮 Pengembangan Selanjutnya
- Mengembangkan ekstraksi fitur otomatis melalui analisis sandbox.
- Menambahkan fitur struktur berkas.
- Melakukan pengujian berdasarkan keluarga malware.
- Mengoptimalkan model dan mengeksplorasi algoritma lainnya.

## ⚠️ Disclaimer
RansomTect merupakan proyek Machine Learning untuk keperluan edukasi dan alat bantu klasifikasi potensi ancaman.
Aplikasi ini **bukan pengganti antivirus atau solusi keamanan siber profesional**. Hasil evaluasi yang tinggi tidak menjamin kemampuan mendeteksi seluruh varian ransomware maupun melindungi perangkat dari serangan nyata.

## 👥 Tim Pengembang
Dikembangkan sebagai proyek kelompok untuk mata kuliah Keamanan Data.
```
Group 3:
38250017  Joanna Angelica Widjaja
38250020  Arron Lieganda
```

**RansomTect — Machine Learning untuk Deteksi Potensi Ancaman Ransomware**
