# Ringkasan Evaluasi Akhir

Dokumen ini dibuat dari file ringkasan eksperimen pada `results/bilstm/` dan `results/cnn/`. Akurasi dinyatakan dalam persen. Peningkatan dinyatakan dalam percentage points (pp). Semua ringkasan model utama menggunakan lima seed (10–14).

## 1. Baseline vs EDA

| Model | Ukuran | Baseline (%) | EDA (%) | Perubahan (pp) |
|---|---:|---:|---:|---:|
| BILSTM | 500 | 75.36 | 80.56 | +5.20 |
| BILSTM | 2000 | 83.67 | 85.47 | +1.80 |
| BILSTM | 5000 | 86.11 | 87.80 | +1.70 |
| BILSTM | full | 87.20 | 88.50 | +1.30 |
| CNN | 500 | 78.85 | 81.86 | +3.01 |
| CNN | 2000 | 85.93 | 86.54 | +0.61 |
| CNN | 5000 | 87.84 | 88.35 | +0.51 |
| CNN | full | 88.23 | 89.04 | +0.81 |

Angka pada tabel merupakan rata-rata tanpa pembobotan dari lima nilai mean dataset. Error bar pada grafik per dataset menunjukkan population standard deviation dari lima seed. Grafik agregat tidak menggunakan error bar gabungan agar variasi antar-dataset tidak tercampur dengan variasi antar-seed.

### Interpretasi

- BiLSTM menunjukkan peningkatan rata-rata pada keempat ukuran training. Peningkatan paling besar muncul pada ukuran 500 (+5,20 pp).
- CNN juga meningkat pada keempat ukuran training. Peningkatan tertinggi muncul pada ukuran 500 (+3,01 pp).
- Peningkatan lebih kecil pada ukuran data yang lebih besar, meskipun besarnya perubahan berbeda antara BiLSTM dan CNN.
- Hasil rata-rata tidak berarti setiap dataset meningkat. Gunakan `model_comparison_by_dataset.csv` untuk melihat perubahan per dataset.

## 2. Eksperimen Tambahan

| Model | Pembanding | Eksperimen tambahan | Rata-rata pembanding (%) | Rata-rata tambahan (%) | Perubahan (pp) |
|---|---|---|---:|---:|---:|
| BiLSTM | EDA, LR=0.001 | EDA, LR=0.0005 | 80.56 | 79.77 | -0.79 |
| CNN | CNN single-filter + EDA | CNN multi-filter + EDA (kernel 3, 4, 5; dropout 0.5) | 81.86 | 81.84 | -0.02 |

### BiLSTM: perubahan learning rate

- Pengujian dilakukan pada ukuran training 500, lima dataset, dan lima seed.
- Rata-rata akurasi turun sekitar 0,79 pp saat learning rate diubah dari 0,001 menjadi 0,0005.
- Dua dataset meningkat (PC dan SST-2), sedangkan tiga dataset menurun (CR, SUBJ, dan TREC).
- Interpretasi harus berhati-hati: notebook mencatat eksperimen utama menggunakan GPU T4 dan eksperimen tambahan menggunakan CPU. Perbedaan perangkat menjadi faktor pembaur sehingga perubahan hasil tidak dapat diatribusikan hanya pada learning rate.

### CNN: multi-filter

- Pengujian dilakukan pada ukuran training 500 dengan lima dataset dan lima seed.
- Arsitektur tambahan menggunakan kernel 3, 4, dan 5, masing-masing 128 filter, lalu menggabungkan hasil pooling dan menggunakan dropout 0,5.
- Rata-rata akurasi berbeda sekitar -0,02 pp dibanding CNN single-filter + EDA. Empat dataset sedikit menurun dan PC meningkat.
- Hasil ini menunjukkan konfigurasi multi-filter yang diuji belum memberikan peningkatan rata-rata. Hasil ini tidak membuktikan bahwa semua konfigurasi multi-filter lebih buruk.

## 3. Perbandingan dengan angka paper

| Model | Eksperimen | Ukuran | Angka paper (%) | Hasil kelompok (%) | Pencapaian (%) |
|---|---|---:|---:|---:|---:|
| BILSTM | baseline | 500 | 75.3 | 75.36 | 100.08 |
| BILSTM | eda | 500 | 79.1 | 80.56 | 101.84 |
| BILSTM | baseline | 2000 | 83.7 | 83.67 | 99.96 |
| BILSTM | eda | 2000 | 84.4 | 85.47 | 101.27 |
| BILSTM | baseline | 5000 | 86.1 | 86.11 | 100.01 |
| BILSTM | eda | 5000 | 87.3 | 87.80 | 100.58 |
| BILSTM | baseline | full | 87.4 | 87.20 | 99.77 |
| BILSTM | eda | full | 88.3 | 88.50 | 100.23 |
| CNN | baseline | 500 | 78.6 | 78.85 | 100.32 |
| CNN | eda | 500 | 80.7 | 81.86 | 101.44 |
| CNN | baseline | 2000 | 85.6 | 85.93 | 100.39 |
| CNN | eda | 2000 | 86.4 | 86.54 | 100.17 |
| CNN | baseline | 5000 | 87.7 | 87.84 | 100.16 |
| CNN | eda | 5000 | 88.3 | 88.35 | 100.06 |
| CNN | baseline | full | 88.3 | 88.23 | 99.92 |
| CNN | eda | full | 88.8 | 89.04 | 100.28 |

Catatan: angka BiLSTM dibandingkan dengan baris RNN pada Table 2 paper sebagai referensi terdekat, tetapi arsitektur kelompok adalah BiLSTM dua arah sehingga bukan arsitektur yang identik. CNN dibandingkan dengan baris CNN paper. Pencapaian dihitung sebagai hasil kelompok dibagi angka referensi paper × 100%.

## 4. Keterbatasan dan kehati-hatian

1. Dataset berasal dari split repository AEDA dan tidak identik dengan split paper EDA.
2. Audit teks pada processed split menemukan duplikasi teks train–test: CR 4 baris test, PC 918, SST-2 2, SUBJ 2, dan TREC 12. Ada baris test dengan label yang berbeda dari label pada train: PC 27 baris dan TREC 1 baris. Hasil test karena itu perlu dibaca dengan keterbatasan potensi leakage tersebut.
3. Implementasi kelompok menggunakan GloVe 840B 300d untuk representasi kata; perbedaan preprocessing, representasi kata, dan arsitektur perlu disebut sebagai deviasi implementasi.
4. Ringkasan yang tersedia mencatat accuracy dan loss, bukan macro-F1. Jangan melaporkan macro-F1 tanpa menjalankan evaluasi tambahan dari prediksi model.
5. CR ukuran 5.000 dan full memakai seluruh 4.067 data training yang sama. Kedua label konfigurasi dipertahankan agar konsisten dengan matriks eksperimen, tetapi bukan dua ukuran data yang berbeda secara aktual.
6. Eksperimen tambahan dilakukan pada ukuran 500 saja; generalisasi temuan ke ukuran training lain belum diuji.

## 5. File visualisasi

- `bilstm_baseline_vs_eda_by_dataset.png`
- `cnn_baseline_vs_eda_by_dataset.png`
- `overall_model_comparison.png`
- `additional_bilstm_learning_rate.png`
- `additional_cnn_multifilter.png`

Semua angka dan grafik dapat dibuat ulang dengan menjalankan `python scripts/build_final_artifacts.py` dari root repository.