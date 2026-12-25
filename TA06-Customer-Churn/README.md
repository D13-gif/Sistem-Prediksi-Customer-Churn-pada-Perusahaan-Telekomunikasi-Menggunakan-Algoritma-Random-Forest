# TA-06 - Prediksi Customer Churn

Sistem prediksi churn pelanggan telekomunikasi menggunakan Random Forest.

## Struktur

- `dataset/`: dataset Telco Customer Churn
- `notebooks/`: notebook eksperimen dan pelatihan
- `models/`: pipeline final dan metadata evaluasi
- `static/`: CSS dan grafik hasil notebook
- `templates/`: halaman Flask
- `app.py`: aplikasi web

## Instalasi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Menjalankan aplikasi

```powershell
python app.py
```

Buka `http://localhost:5000`.

## Pengujian

```powershell
python test_app.py
```

Pengujian mencakup kelima rute, prediksi valid, validasi rentang numerik, dan validasi kategori.

## Menjalankan ulang notebook

```powershell
jupyter nbconvert --to notebook --execute notebooks\TA06_Random_Forest.ipynb --inplace --ExecutePreprocessor.timeout=600
```

Notebook membangun pipeline, menjalankan eksperimen `n_estimators` dan `max_depth`, menyimpan model final, metadata, serta grafik.

## Halaman aplikasi

- `/`: ringkasan dataset, distribusi churn, performa model, dan interpretasi singkat.
- `/dataset`: dimensi, daftar fitur, statistik numerik, serta distribusi tenure dan kontrak.
- `/evaluation`: eksperimen hyperparameter, classification report, confusion matrix, dan interpretasi FP/FN.
- `/feature-importance`: 10 fitur teratas beserta interpretasi dan rekomendasi retensi.
- `/prediction`: formulir pelanggan, validasi backend, hasil kelas, dan probabilitas kedua kelas.

## Deployment Vercel

Pipeline `models/random_forest_pipeline.joblib` disimpan menggunakan Scikit-Learn
1.8.0. Versi tersebut dipatok di `requirements.txt` karena struktur internal
Random Forest saat diserialisasi tidak kompatibel dengan Scikit-Learn 1.10.0.
Jangan menaikkan versi Scikit-Learn tanpa melatih dan memvalidasi ulang pipeline.

Saat deploy:

1. Pastikan dataset, `models/random_forest_pipeline.joblib`,
   `models/model_metadata.json`, `templates/`, dan `static/` ikut terunggah.
2. Gunakan Python 3.12 atau versi yang didukung build Vercel dan pasang
   dependency dari `requirements.txt`.
3. Setelah mengubah pin versi, lakukan redeploy dengan build cache dibersihkan
   agar instalasi Scikit-Learn 1.10.0 sebelumnya tidak digunakan kembali.
4. Verifikasi dashboard dan `/prediction` setelah deployment. Jangan
   menganggap deploy berhasil sebelum halaman tersebut terbuka dan prediksi
   memuat pipeline.

Untuk menjalankan lokal, gunakan `python app.py`; aplikasi membaca port dari
environment variable `PORT` dan default ke `5000`.
