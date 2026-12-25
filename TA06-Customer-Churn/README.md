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

## Deployment Render

Gunakan `app.py` sebagai entrypoint melalui perintah `python app.py`. Render dapat menggunakan environment variable `PORT`.
