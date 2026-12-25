# ATURAN IMPLEMENTASI PROYEK TA-06

## Sistem Prediksi Customer Churn Menggunakan Algoritma Random Forest

Dokumen ini menjadi pedoman utama implementasi proyek Tugas Akhir 06
(TA-06). Seluruh pengembangan notebook, model machine learning, aplikasi
web, evaluasi, dan dokumentasi harus mengikuti aturan berikut agar hasil
akhir konsisten dengan rancangan proyek dan Modul Praktikum 06.

------------------------------------------------------------------------

## 1. Identitas dan Tujuan Proyek

**Judul proyek:** Sistem Prediksi Customer Churn pada Perusahaan
Telekomunikasi Menggunakan Algoritma Random Forest.

**Dataset:** Telco Customer Churn\
Sumber: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

**File dataset lokal:** `dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv`

**Tujuan sistem:** 1. Memprediksi apakah pelanggan berpotensi berhenti
berlangganan (`Churn`). 2. Mengidentifikasi fitur yang paling
berpengaruh terhadap prediksi churn. 3. Menguji pengaruh hyperparameter
`n_estimators` dan `max_depth` terhadap performa serta kestabilan model.
4. Menyajikan hasil prediksi dan informasi pendukung melalui aplikasi
web. 5. Menghasilkan business insight dan rekomendasi retensi pelanggan
berdasarkan hasil analisis.

**Jenis masalah:** Supervised Learning -- Binary Classification.

**Target:** - `No`: pelanggan tidak churn. - `Yes`: pelanggan churn.

Jangan mengubah tujuan proyek atau mengganti algoritma utama. Algoritma
yang dioptimalkan dalam TA-06 adalah Random Forest, bukan kompetisi
membandingkan banyak algoritma.

------------------------------------------------------------------------

## 2. Ketentuan Dataset

Dataset yang digunakan memiliki 7.043 baris dan 21 kolom pada file yang
telah diperiksa. Kolom target adalah `Churn`.

### 2.1 Kelompok fitur

-   Identitas: `customerID`
-   Demografi: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
-   Layanan: `PhoneService`, `MultipleLines`, `InternetService`
-   Layanan tambahan: `OnlineSecurity`, `OnlineBackup`,
    `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
-   Kontrak dan pembayaran: `Contract`, `PaperlessBilling`,
    `PaymentMethod`
-   Keuangan dan masa berlangganan: `tenure`, `MonthlyCharges`,
    `TotalCharges`
-   Target: `Churn`

### 2.2 Aturan penggunaan kolom

1.  `customerID` hanya merupakan identitas pelanggan dan wajib
    dikeluarkan dari fitur model.
2.  `Churn` adalah target (`y`) dan tidak boleh masuk ke fitur (`X`).
3.  `TotalCharges` harus dikonversi menjadi numerik dengan penanganan
    nilai yang tidak valid.
4.  Kolom kategorikal harus diubah ke representasi numerik menggunakan
    One-Hot Encoding.
5.  `SeniorCitizen` dapat diperlakukan sebagai fitur numerik biner.
6.  Jangan menghapus fitur hanya karena dugaan pribadi. Penghapusan
    fitur harus memiliki alasan dan dicatat.
7.  Jangan mengarang nilai, hasil eksperimen, akurasi, atau ranking
    feature importance.

### 2.3 Pemeriksaan awal yang wajib

-   Jumlah baris dan kolom.
-   Tipe data setiap kolom.
-   Missing values.
-   Duplikasi baris dan identitas.
-   Distribusi kelas `Churn`.
-   Statistik deskriptif fitur numerik.
-   Distribusi fitur kategorikal.
-   Nilai tidak valid pada `TotalCharges`.

Pada file yang diperiksa, terdapat 11 nilai `TotalCharges` yang tidak
langsung dapat dikonversi menjadi angka. Pastikan nilai tersebut
ditangani secara eksplisit, misalnya dengan konversi `errors='coerce'`
lalu imputasi menggunakan median yang dipelajari hanya dari data
training melalui pipeline. Catat jumlah nilai yang terdampak.

------------------------------------------------------------------------

## 3. Struktur Folder Proyek

Gunakan struktur berikut. Nama file boleh disesuaikan hanya jika seluruh
referensi/import ikut diperbarui secara konsisten.

``` text
TA06-Customer-Churn/
│
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── TA06_Random_Forest.ipynb
│
├── models/
│   ├── random_forest_pipeline.joblib
│   └── model_metadata.json
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   └── images/
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dataset.html
│   ├── evaluation.html
│   ├── feature_importance.html
│   └── prediction.html
│
├── app.py
├── requirements.txt
├── README.md
├── aturan.md
└── .gitignore
```

**Catatan:** Simpan seluruh preprocessing dan model dalam satu
`Pipeline`/`ColumnTransformer` yang dapat diserialisasi. Jika
menggunakan satu file pipeline, jangan menyimpan preprocessing dan model
dalam objek yang saling tidak cocok. File metadata dapat berisi nama
fitur, konfigurasi terpilih, tanggal pelatihan, dan metrik evaluasi.

------------------------------------------------------------------------

## 4. Aturan Implementasi Notebook

Notebook `notebooks/TA06_Random_Forest.ipynb` harus rapi, berurutan,
dapat dijalankan dari awal sampai akhir, dan memuat bagian berikut.

### 4.1 Persiapan dan pemahaman data

1.  Import library yang diperlukan.
2.  Baca dataset dari folder `dataset/`.
3.  Tampilkan `head()`, `shape`, `info()`, dan statistik deskriptif.
4.  Periksa missing values, duplikasi, dan distribusi target.
5.  Buat visualisasi distribusi target churn.
6.  Berikan penjelasan singkat untuk temuan penting.

Library utama: - pandas - numpy - matplotlib - seaborn - scikit-learn -
joblib

### 4.2 Pemisahan fitur dan target

-   `X` berisi seluruh fitur kecuali `customerID` dan `Churn`.
-   `y` berisi kolom `Churn`.
-   Lakukan train-test split dengan ketentuan:
    -   Training: 80%
    -   Testing: 20%
    -   `random_state` tetap, misalnya `42`.
    -   Gunakan `stratify=y` agar proporsi target pada training dan
        testing tetap terjaga.

Data testing tidak boleh digunakan untuk fitting preprocessing, memilih
parameter, atau mengambil keputusan selama eksperimen.

### 4.3 Preprocessing tanpa data leakage

Gunakan `ColumnTransformer` dan `Pipeline` dari Scikit-Learn.

Ketentuan: 1. Fitur numerik: imputasi missing values menggunakan median.
2. Fitur kategorikal: imputasi missing values menggunakan modus atau
strategi yang sesuai, lalu One-Hot Encoding. 3. Gunakan
`handle_unknown='ignore'` pada One-Hot Encoder agar input kategori baru
tidak menyebabkan aplikasi gagal. 4. Jangan melakukan `fit`
preprocessing pada seluruh dataset sebelum train-test split. 5.
Preprocessing harus di-fit hanya pada data training dan diterapkan ke
testing melalui pipeline. 6. Jangan melakukan normalisasi secara
otomatis tanpa alasan. Random Forest berbasis pohon umumnya tidak
memerlukan standardisasi fitur. 7. Pastikan urutan dan nama fitur
konsisten saat training, evaluasi, penyimpanan, dan prediksi web.

Untuk `TotalCharges`, konversi ke numerik harus dilakukan sebelum
pipeline. Nilai kosong hasil konversi ditangani oleh imputasi numerik
yang di-fit pada training.

### 4.4 Ketidakseimbangan kelas

Tampilkan jumlah dan persentase kelas `No` dan `Yes` pada keseluruhan
data serta data training/testing.

Jangan hanya mengandalkan accuracy. Gunakan setidaknya: - Precision -
Recall - F1-score - Confusion Matrix

`class_weight='balanced'` boleh diuji sebagai eksperimen tambahan,
tetapi bukan pengganti eksperimen wajib. Jika digunakan, catat sebagai
konfigurasi tambahan dan jangan menyajikan hasilnya seolah-olah bagian
dari variasi parameter wajib.

Jika melakukan resampling, resampling hanya boleh diterapkan pada data
training di dalam proses validasi yang benar. Jangan melakukan
oversampling sebelum split karena dapat menyebabkan data leakage.

------------------------------------------------------------------------

## 5. Aturan Modeling dan Eksperimen Hyperparameter

Model utama wajib menggunakan `RandomForestClassifier` dari
Scikit-Learn. Tetapkan `random_state` agar eksperimen dapat
direproduksi. Gunakan `n_jobs=-1` bila sesuai dengan kapasitas
perangkat.

### 5.1 Skenario A -- Pengaruh `n_estimators`

Uji nilai berikut secara tepat:

``` python
[10, 50, 100, 200, 500]
```

Ketentuan: 1. Gunakan preprocessing, data split, dan parameter lain yang
sama. 2. Latih model untuk setiap nilai `n_estimators`. 3. Catat minimal
akurasi training dan akurasi testing. 4. Buat grafik garis dengan sumbu
X jumlah pohon dan sumbu Y akurasi testing. 5. Sajikan hasil dalam
tabel. 6. Analisis apakah penambahan pohon meningkatkan performa dan
kapan hasil mulai stabil. 7. Jangan menganggap nilai terbesar otomatis
merupakan yang terbaik.

### 5.2 Pemilihan `n_estimators`

Pilih satu nilai dari Skenario A berdasarkan performa testing dan
kestabilan. Jelaskan alasan pemilihannya. Jika beberapa nilai memiliki
performa hampir sama, pertimbangkan efisiensi komputasi dan konsistensi
hasil.

Jangan memilih parameter berdasarkan akurasi training saja.

### 5.3 Skenario B -- Pengaruh `max_depth`

Gunakan nilai `n_estimators` terpilih dari Skenario A. Uji nilai
berikut:

``` python
[None, 3, 5, 10, 20]
```

Ketentuan: 1. Parameter lain harus dijaga sama. 2. Latih model untuk
setiap nilai `max_depth`. 3. Catat akurasi training dan testing. 4. Buat
grafik perbandingan training vs testing. 5. Sajikan tabel hasil. 6.
Analisis kesenjangan training dan testing untuk mengidentifikasi
indikasi overfitting. 7. Jangan menyimpulkan overfitting hanya dari satu
angka; jelaskan berdasarkan pola perbandingan training dan testing.

### 5.4 Validasi dan pemilihan model

-   Data testing 20% harus tetap menjadi evaluasi akhir yang tidak
    disentuh selama pemilihan parameter.
-   Untuk pemilihan parameter yang lebih kuat, gunakan cross-validation
    pada data training saja.
-   Jika cross-validation digunakan, jelaskan metode dan jumlah fold.
-   Jika mengikuti eksperimen dasar modul tanpa cross-validation,
    nyatakan keterbatasannya secara jujur.
-   Setelah konfigurasi dipilih, lakukan evaluasi final satu kali pada
    data testing.
-   Catat konfigurasi final `n_estimators`, `max_depth`, dan parameter
    lain yang digunakan.

------------------------------------------------------------------------

## 6. Evaluasi Model Final

Model final harus dievaluasi pada data testing yang tidak digunakan
untuk pelatihan.

Tampilkan: 1. Accuracy. 2. Classification report yang memuat precision,
recall, F1-score, dan support untuk masing-masing kelas. 3. Confusion
matrix dengan label kelas yang jelas. 4. Akurasi training dan testing
untuk membantu analisis generalisasi. 5. Jika memungkinkan, ROC-AUC dan
kurva ROC sebagai metrik tambahan, bukan pengganti metrik wajib.

Untuk kasus churn, perhatikan kelas positif `Yes`. Recall kelas churn
penting karena menunjukkan seberapa banyak pelanggan yang benar-benar
churn berhasil terdeteksi. Precision juga perlu dijelaskan karena
menunjukkan ketepatan pelanggan yang ditandai berisiko churn.

Jangan menyatakan model "sangat baik" hanya berdasarkan accuracy.
Jelaskan trade-off precision dan recall serta konsekuensi false positive
dan false negative dalam konteks bisnis.

------------------------------------------------------------------------

## 7. Aturan Feature Importance

1.  Gunakan model final terbaik.
2.  Ekstrak `feature_importances_` dari Random Forest.
3.  Ambil 10 fitur dengan nilai importance tertinggi.
4.  Buat bar chart horizontal agar nama fitur mudah dibaca.
5.  Sajikan tabel nama fitur dan nilai importance.
6.  Jelaskan makna fitur teratas dalam konteks bisnis telekomunikasi.
7.  Pastikan nama fitur hasil One-Hot Encoding dapat ditampilkan dengan
    benar.

**Penting:** Feature importance bawaan Random Forest menunjukkan
kontribusi relatif fitur terhadap pemisahan pada pohon, bukan bukti
sebab-akibat. Jangan menyatakan bahwa suatu fitur menyebabkan pelanggan
churn hanya berdasarkan nilai importance. Jika diperlukan, permutation
importance dapat ditambahkan sebagai analisis pendukung.

------------------------------------------------------------------------

## 8. Business Insight

Ubah hasil model menjadi wawasan yang dapat dipahami perusahaan
telekomunikasi.

Analisis dapat membahas: - Karakteristik pelanggan yang diprediksi
berisiko churn. - Jenis kontrak yang berkaitan dengan tingkat churn. -
Hubungan masa berlangganan dengan risiko churn. - Pola biaya bulanan dan
total biaya. - Layanan tambahan yang memiliki nilai feature importance
tinggi.

Rekomendasi dapat berupa: - Penawaran program loyalitas. - Evaluasi
paket atau biaya berlangganan. - Edukasi dan peningkatan layanan
pelanggan. - Penawaran kontrak jangka panjang. - Pendampingan pelanggan
yang baru berlangganan.

Rekomendasi harus ditautkan pada hasil analisis yang benar-benar
ditemukan. Hindari klaim kausal. Prediksi model merupakan alat bantu
pengambilan keputusan, bukan kepastian bahwa pelanggan akan berhenti.

------------------------------------------------------------------------

## 9. Aturan Penyimpanan Model

1.  Simpan pipeline preprocessing dan Random Forest final dalam satu
    artefak, misalnya `models/random_forest_pipeline.joblib`.
2.  Simpan metadata konfigurasi dan metrik dalam
    `models/model_metadata.json`.
3.  Pastikan model yang disimpan adalah model final setelah konfigurasi
    dipilih.
4.  Uji proses load ulang model dan lakukan prediksi pada beberapa baris
    data testing.
5.  Pastikan hasil prediksi setelah load ulang konsisten dengan hasil
    sebelum penyimpanan.
6.  Jangan melakukan preprocessing ulang secara manual di aplikasi web
    jika pipeline sudah menangani preprocessing.
7.  Jangan menyimpan data pribadi pelanggan atau file rahasia ke
    repositori publik.

------------------------------------------------------------------------

## 10. Aturan Implementasi Aplikasi Web

Gunakan: - Backend: Python Flask. - Machine Learning: Scikit-Learn. -
Frontend: HTML, CSS, Bootstrap, dan JavaScript seperlunya. - Grafik:
Matplotlib/Seaborn yang disimpan sebagai gambar atau library visualisasi
web.

Aplikasi minimal memiliki lima halaman berikut.

### 10.1 Dashboard (`/`)

Menampilkan: - Ringkasan jumlah pelanggan. - Jumlah dan persentase churn
serta non-churn. - Grafik distribusi churn. - Ringkasan performa model
final.

### 10.2 Data Overview (`/dataset`)

Menampilkan: - Informasi dataset. - Jumlah baris dan kolom. - Daftar
fitur. - Ringkasan statistik yang relevan. - Distribusi kelas target.

Jangan menampilkan `customerID` secara tidak perlu.

### 10.3 Model Evaluation (`/evaluation`)

Menampilkan: - Hasil eksperimen `n_estimators`. - Hasil eksperimen
`max_depth`. - Grafik dan tabel eksperimen. - Classification report. -
Confusion matrix. - Konfigurasi model final.

### 10.4 Feature Importance (`/feature-importance`)

Menampilkan: - Grafik 10 fitur teratas. - Tabel nilai importance. -
Penjelasan singkat interpretasi fitur.

### 10.5 Prediction (`/prediction`)

Menyediakan formulir input fitur pelanggan yang diperlukan model, tidak
termasuk `customerID` dan `Churn`.

Ketentuan: 1. Nama field dan pilihan kategori harus sesuai dengan
dataset. 2. Validasi input numerik, rentang nilai, dan field wajib. 3.
Input dikirim ke pipeline tersimpan untuk diprediksi. 4. Tampilkan hasil
klasifikasi `Churn` atau `No Churn`. 5. Jika model mendukung
`predict_proba`, tampilkan probabilitas untuk kelas `Yes` dan `No`
dengan label yang jelas. 6. Jangan menyebut probabilitas sebagai
kepastian. 7. Tampilkan penjelasan singkat dan rekomendasi yang relevan.
8. Tangani input tidak valid dengan pesan yang mudah dipahami. 9. Jangan
mengubah urutan atau nama fitur secara manual dengan cara yang
membuatnya berbeda dari pipeline training.

### 10.6 Desain antarmuka

Gunakan desain dashboard yang: - Konsisten pada semua halaman. -
Responsif untuk desktop dan perangkat mobile. - Memiliki navigasi yang
jelas. - Menggunakan warna dan tipografi yang mudah dibaca. -
Menampilkan grafik dengan judul, label sumbu, dan legenda. - Tidak
mengisi halaman dengan angka atau grafik yang tidak memiliki penjelasan.

------------------------------------------------------------------------

## 11. Keamanan dan Kualitas Aplikasi

1.  Validasi seluruh input dari pengguna.
2.  Jangan mengizinkan upload atau eksekusi file sembarang.
3.  Jangan mengekspos traceback, path lokal, atau informasi sensitif
    kepada pengguna.
4.  Simpan secret/configuration di environment variables bila
    diperlukan.
5.  Jangan memasukkan file dataset besar atau artefak sensitif ke GitHub
    tanpa pertimbangan.
6.  Tambahkan `.gitignore` untuk virtual environment, cache, file
    sementara, dan konfigurasi rahasia.
7.  Pastikan aplikasi menampilkan pesan error yang wajar jika model
    belum tersedia.
8.  Uji semua halaman dan alur prediksi sebelum deployment.

------------------------------------------------------------------------

## 12. Deployment dan GitHub

Target deployment yang direncanakan adalah Render, dengan kode sumber di
GitHub.

Sebelum deployment: 1. Pastikan aplikasi dapat berjalan secara lokal. 2.
Pastikan `requirements.txt` berisi seluruh dependency yang diperlukan.
3. Pastikan path model menggunakan path relatif yang aman. 4. Pastikan
model dapat dimuat pada lingkungan deployment. 5. Pastikan konfigurasi
port mengikuti environment deployment. 6. Uji dashboard, halaman
evaluasi, feature importance, dan prediksi setelah deployment. 7.
Dokumentasikan URL deployment pada README.

Jangan menyatakan deployment berhasil sebelum URL benar-benar diuji.

------------------------------------------------------------------------

## 13. Laporan Analisis PDF

Laporan harus menjelaskan proses dan hasil proyek, bukan hanya
menempelkan kode.

Struktur isi yang disarankan: 1. Judul dan identitas. 2. Abstrak. 3.
Pendahuluan dan latar belakang masalah churn. 4. Tujuan penelitian. 5.
Deskripsi dataset dan fitur. 6. Metodologi preprocessing. 7. Metode
Random Forest. 8. Skenario eksperimen `n_estimators`. 9. Skenario
eksperimen `max_depth`. 10. Hasil evaluasi model final. 11. Feature
importance. 12. Business insight dan rekomendasi. 13. Kesimpulan. 14.
Daftar pustaka.

Semua tabel, grafik, angka, dan kesimpulan dalam laporan harus berasal
dari hasil notebook yang benar-benar dijalankan. Jangan menyalin angka
ilustrasi atau membuat hasil eksperimen fiktif.

Ikuti template jurnal yang ditentukan dosen apabila template tersebut
tersedia.

------------------------------------------------------------------------

## 14. Video Demo

Buat video berdurasi 3--5 menit sesuai ketentuan modul.

Isi video: 1. Perkenalan singkat dan tujuan proyek. 2. Penjelasan
dataset dan target churn. 3. Ringkasan preprocessing. 4. Penjelasan
eksperimen `n_estimators` dan `max_depth`. 5. Hasil evaluasi dan feature
importance. 6. Demonstrasi aplikasi web dan prediksi. 7. Kesimpulan
serta business insight.

Video harus menjelaskan temuan eksperimen, bukan hanya membaca kode.

------------------------------------------------------------------------

## 15. Kriteria Penerimaan (Acceptance Criteria)

Proyek dinyatakan siap dikumpulkan apabila seluruh poin berikut
terpenuhi.

### Notebook

-   [ ] Notebook dapat dijalankan dari awal sampai akhir.
-   [ ] Dataset dibaca dari lokasi yang benar.
-   [ ] Preprocessing dan split tidak menyebabkan data leakage.
-   [ ] Split training/testing menggunakan rasio 80:20 dan stratifikasi
    target.
-   [ ] Eksperimen `n_estimators` memakai 10, 50, 100, 200, dan 500.
-   [ ] Eksperimen `max_depth` memakai None, 3, 5, 10, dan 20.
-   [ ] Grafik dan tabel kedua eksperimen tersedia.
-   [ ] Feature importance 10 teratas tersedia.
-   [ ] Classification report dan confusion matrix tersedia.
-   [ ] Analisis overfitting dan business insight ditulis berdasarkan
    hasil aktual.
-   [ ] Model final berhasil disimpan dan dimuat kembali.

### Aplikasi web

-   [ ] Dashboard tersedia.
-   [ ] Data Overview tersedia.
-   [ ] Model Evaluation tersedia.
-   [ ] Feature Importance tersedia.
-   [ ] Prediction tersedia dan berfungsi.
-   [ ] Validasi input dan penanganan error berfungsi.
-   [ ] Model yang digunakan sama dengan model final dari notebook.
-   [ ] Aplikasi responsif dan dapat dijalankan lokal.

### Pengumpulan

-   [ ] Repository GitHub atau folder ZIP berisi kode yang diperlukan.
-   [ ] Notebook `.ipynb` tersedia.
-   [ ] Aplikasi web tersedia.
-   [ ] Laporan analisis PDF tersedia.
-   [ ] Video demo berdurasi 3--5 menit tersedia.
-   [ ] README menjelaskan instalasi, cara menjalankan, struktur folder,
    dan deployment.

------------------------------------------------------------------------

## 16. Larangan dan Hal yang Harus Dihindari

-   Jangan mengganti Random Forest dengan algoritma lain sebagai model
    utama.
-   Jangan menghapus eksperimen wajib dari modul.
-   Jangan menggunakan data testing untuk fitting preprocessing atau
    memilih parameter.
-   Jangan melakukan encoding secara terpisah dan tidak konsisten antara
    training dan prediksi web.
-   Jangan memasukkan `customerID` atau `Churn` sebagai fitur.
-   Jangan mengarang hasil akurasi, grafik, feature importance, atau
    business insight.
-   Jangan menyimpulkan model terbaik hanya berdasarkan training
    accuracy.
-   Jangan mengklaim hubungan sebab-akibat dari feature importance.
-   Jangan menyebut hasil prediksi sebagai kepastian.
-   Jangan membuat halaman web yang hanya berupa tampilan statis;
    formulir prediksi harus benar-benar terhubung dengan model.

------------------------------------------------------------------------

## 17. Referensi Teknis

-   Dataset Kaggle:
    https://www.kaggle.com/datasets/blastchar/telco-customer-churn
-   Scikit-Learn Random Forest:
    https://scikit-learn.org/stable/modules/ensemble.html#forests-of-randomized-trees
-   Scikit-Learn Pipeline:
    https://scikit-learn.org/stable/modules/compose.html
-   Scikit-Learn ColumnTransformer:
    https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
-   Scikit-Learn Model Evaluation:
    https://scikit-learn.org/stable/modules/model_evaluation.html
-   Flask Documentation: https://flask.palletsprojects.com/

------------------------------------------------------------------------

## 18. Instruksi Utama untuk Implementasi

Gunakan dokumen `aturan.md` ini sebagai acuan utama selama pengembangan
proyek TA-06. Implementasi harus dilakukan bertahap dan setiap tahap
harus diuji sebelum melanjutkan ke tahap berikutnya.

Prioritas pengerjaan: 1. Selesaikan notebook dan preprocessing. 2.
Jalankan seluruh eksperimen Random Forest. 3. Evaluasi dan tetapkan
model final berdasarkan hasil aktual. 4. Simpan pipeline final dan
verifikasi prediksi setelah model dimuat ulang. 5. Bangun aplikasi web
yang menggunakan pipeline final tersebut. 6. Lakukan pengujian lokal dan
deployment. 7. Susun laporan PDF dan video demo berdasarkan hasil yang
benar-benar diperoleh.

Jika terdapat keputusan teknis yang belum ditentukan dalam dokumen ini,
pilih pendekatan yang paling konsisten dengan Modul Praktikum 06,
hindari data leakage, dokumentasikan keputusan tersebut, dan jangan
mengubah tujuan utama proyek.
