Analisis dan Prediksi Yield Padi Berbasis Data GDHY

Proyek ini bertujuan untuk melakukan Analisis Data Eksploratif (EDA) dan membangun model prediksi anomali hasil panen padi (rice yield) menggunakan dataset Global Dataset of Historical Yields (GDHY). Proyek ini mencakup pengolahan data format NetCDF (.nc4), pembersihan data, analisis spasial, dan pelatihan model Machine Learning.

📊 Deskripsi Dataset

Dataset yang digunakan adalah GDHY v1.2/v1.3 yang berisi data hasil panen historis global dalam format grid (0.5° x 0.5°). Data ini mencakup berbagai jenis tanaman seperti padi (rice), jagung (maize), kedelai (soybean), dan gandum (wheat).

🔍 Alur Analisis (EDA)

Tahapan yang dilakukan dalam notebook eksplorasi data meliputi:

1. Ekstraksi & Pemuatan Data
   
   Mengekstrak file ZIP dan menggabungkan file NetCDF tahunan menjadi satu objek xarray.DataArray yang memiliki dimensi waktu, lintang (lat), dan bujur (lon).

2. Pembersihan Data (Data Cleaning)
   
   - Menghapus nilai sentinel.
  
   - Melakukan capping atau pembatasan nilai yield maksimal (misal: 15.0 ton/ha) untuk menghindari outlier fisik yang tidak realistis.

3. Analisis Struktur
   
   Memeriksa bentuk data (shape), koordinat, dan atribut memori data.

4. Analisis Spasial
   
   Memetakan distribusi yield secara global untuk mengidentifikasi area produksi utama.

5. Analisis Residual
   
   Memeriksa distribusi residual antara nilai aktual dan prediksi untuk mendeteksi adanya kebocoran data (leakage).

🤖 Pemodelan dan Evaluasi

Proyek ini menggunakan pendekatan regresi untuk memprediksi anomali yield:

1. Preprocessing: Standarisasi fitur menggunakan StandardScaler.

2. Validasi: Menggunakan TimeSeriesSplit untuk menangani data deret waktu secara benar.

3. Evaluasi Model:
   
   - Peta Akurasi: Visualisasi korelasi (Pearson r) antar piksel secara spasial.
  
   - Metrik: RMSE, MAE, dan koefisien korelasi digunakan untuk mengukur performa model.
  
   - Analisis Wilayah: Identifikasi 10 piksel/wilayah dengan tingkat kesulitan prediksi tertinggi (RMSE tertinggi).

🛠 Tools

- Programming Language: **Python**

- Library
  
  - `xarray`
  - `pandas` & `numpy`
  - `sckit-learn`
  - `matplotlib` & `seaborn`
  - `scipy`