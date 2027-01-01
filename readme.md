# Analisis dan Prediksi Hasil Panen Padi dengan Data GDHY

Proyek ini mempelajari hasil panen padi dunia tahun 1981–2016 dan menguji seberapa baik hasil panen tahun depan bisa diprediksi dari data masa lalu.

## Hasil utama

| Pertanyaan | Jawaban |
|---|---|
| Apakah hasil panen naik? | Ya. Pada 6.939 sel yang sama, rata-ratanya naik dari 3,00 t/ha (1982) menjadi 4,98 t/ha (2015). |
| Apakah machine learning membantu? | Sedikit. RMSE Random Forest 2,9% lebih rendah daripada rata-rata tiga tahun terakhir. |
| Apakah indeks El Niño (ONI) memperbaiki prediksi per sel? | Tidak. Kesalahan prediksi justru naik 1–4%. |
| Apakah El Niño berhubungan dengan panen di Indonesia dan Malaysia? | Ada indikasi panen lebih rendah sesudah El Niño (r = −0,44), tetapi belum terbukti kuat. |

Hasil pada tahun uji 2009–2016:

| Metode | RMSE (t/ha) | MAE (t/ha) | R² |
|---|---|---|---|
| Random Forest | 0,722 | 0,471 | 0,942 |
| Rata-rata 3 tahun terakhir | 0,744 | 0,496 | 0,939 |

Selang 95% untuk penurunan RMSE adalah 0,6% sampai 5,3%. Random Forest menang di 6 dari 8 tahun uji.

R² tinggi pada kedua metode karena beda antarlokasi sangat besar. Karena itu, bandingkan model dengan rata-rata sederhana, jangan hanya melihat R².

## Koreksi dari versi sebelumnya

- **R² = 1,0 dihapus.** Hasil panen yang mau ditebak ikut menjadi fitur, jadi model hanya menyalin jawabannya.
- **Tren tidak lagi melihat masa depan.** Dulu tren tiap sel dihitung dari 1981–2016, termasuk tahun uji. Sekarang hanya dari tahun-tahun sebelum tahun yang diprediksi.
- **Ada pembanding sederhana.** Dulu model disebut terbaik walaupun R²-nya untuk anomali negatif (−0,015).
- **Kesimpulan El Niño berbalik arah.** Dulu tertulis bahwa El Niño menaikkan hasil panen Asia Tenggara. Perhitungannya memakai ONI Juni–Agustus tahun yang sama, yaitu sesudah panen utama Indonesia. Dengan ONI sebelum panen, hubungannya negatif.
- **ONI memakai data resmi NOAA.** Nilai yang diketik manual berbeda sampai 0,7 °C pada 2016.
- **Nama wilayah dibetulkan.** Kotak yang dulu disebut Asia Tenggara sebenarnya hanya mencakup Indonesia, Malaysia, dan sekitarnya.

## Isi repositori

| Berkas | Isi |
|---|---|
| `EDA.ipynb` | Mutu data, peta, tren, dan hubungan dengan El Niño |
| `train.ipynb` | Fitur, pembanding, model, evaluasi, dan wilayah yang sulit diprediksi |
| `padi.py` | Fungsi yang dipakai kedua notebook |
| `oni_noaa.csv` | Indeks ONI 1980–2016 dari NOAA/CPC |
| `gdhy_v1.2_v1.3_20190128.zip` | Data GDHY, dibaca langsung tanpa perlu diekstrak |

## Cara menjalankan

```bash
pip install -r requirements.txt
jupyter notebook
```

`EDA.ipynb` selesai dalam beberapa detik dan `train.ipynb` sekitar satu sampai dua menit di laptop.

## Cara evaluasi

1. Untuk tiap tahun uji, model dilatih ulang hanya dengan data tahun-tahun sebelumnya.
2. Tahun 1996–2008 dipakai untuk memilih model dan pembanding, lalu 2009–2016 untuk menilai pilihan itu.
3. Ketidakpastian dihitung dengan mengambil ulang tahun, karena kesalahan sel-sel dalam tahun yang sama saling mirip.

## Batasan

- GDHY adalah taksiran dari statistik nasional dan data satelit, bukan hasil pengukuran di tiap lokasi.
- Data 2011–2016 disusun dengan cara berbeda, dan lebih dari 1.200 sel hilang sejak 2011.
- Model belum memakai hujan, suhu, irigasi, atau luas panen.
- Hanya ada delapan tahun uji, jadi keunggulan kecil model masih bisa berubah.

## Sumber data

- Iizumi, T. & Sakai, T. (2020). The global dataset of historical yields for major crops 1981–2016. *Scientific Data* 7, 97. [doi:10.1038/s41597-020-0433-7](https://doi.org/10.1038/s41597-020-0433-7). Data: [PANGAEA.909132](https://doi.org/10.1594/PANGAEA.909132), lisensi CC BY 4.0.
- NOAA Climate Prediction Center, [Oceanic Niño Index](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt), diunduh 1 Januari 2027.
