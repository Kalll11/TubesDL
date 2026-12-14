# Paper to Code

## 1. Paper Referensi

- Judul: EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks
- Penulis: Jason Wei dan Kai Zou
- Tahun: 2019
- DOI: https://doi.org/10.18653/v1/D19-1670
- Paper: https://aclanthology.org/D19-1670/
- Repository referensi: https://github.com/jasonwei20/eda_nlp

## 2. Pemetaan Paper ke Implementasi BiLSTM

| Bagian Paper | File Implementasi | Keterangan |
|---|---|---|
| Section 2 - EDA | `src/eda.py` | Implementasi SR, RI, RS, dan RD. |
| Section 3.1 - Benchmark Datasets | `src/preprocessing.py` | Preprocessing lima dataset klasifikasi teks. |
| Section 3.2 - Text Classification Models | `src/embedding.py` | Representasi teks menggunakan GloVe. |
| Section 3.2 - Text Classification Models | `src/lstm.py` | Implementasi arsitektur BiLSTM. |
| Section 4.1 - EDA Makes Gains | `src/train_lstm.py` | Training baseline tanpa augmentasi. |
| Section 4.1 - EDA Makes Gains | `src/train_lstm_eda.py` | Training menggunakan data hasil augmentasi EDA. |
| Table 2 - Average Performances | `notebooks/bilstm_experiments.ipynb` | Evaluasi dan perbandingan akurasi. |

## 3. Dataset

Dataset yang digunakan mengikuti lima jenis dataset pada paper, yaitu CR, PC, SST-2, SUBJ, dan TREC.

| Dataset | Training | Testing | Jumlah Kelas |
|---|---:|---:|---:|
| CR | 4067 | 451 | 2 |
| PC | 40000 | 5806 | 2 |
| SST-2 | 7791 | 1821 | 2 |
| SUBJ | 9000 | 1000 | 2 |
| TREC | 5452 | 500 | 6 |

Sumber dataset: https://github.com/akkarimi/aeda_nlp/tree/master/data

Data melalui tahap preprocessing sebelum dikonversi menjadi representasi numerik menggunakan GloVe berdimensi 300.

## 4. Arsitektur BiLSTM

Arsitektur model mengikuti implementasi RNN pada repository referensi.

| Layer | Konfigurasi |
|---|---|
| Input | Sequence dengan embedding 300 dimensi |
| Bidirectional LSTM | 64 units |
| Dropout | 0.5 |
| Bidirectional LSTM | 32 units |
| Dropout | 0.5 |
| Dense | 20 units, ReLU |
| Output | Softmax |

## 5. Konfigurasi Training

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Categorical crossentropy |
| Evaluation metric | Accuracy |
| Batch size | 1024 |
| Validation split | 10% |
| Early stopping | Validation loss |
| Patience | 3 |
| Training size | 500, 2000, 5000, full |
| Random seed | 10, 11, 12, 13, 14 |

Untuk dataset dengan jumlah data kurang dari ukuran training yang ditentukan, seluruh data training yang tersedia digunakan.

## 6. Hasil Reproduksi BiLSTM

Perbandingan menggunakan rata-rata akurasi lima dataset berdasarkan Table 2 pada paper.

| Training Size | Baseline Paper | Baseline Reproduksi | EDA Paper | EDA Reproduksi |
|---|---:|---:|---:|---:|
| 500 | 75.30% | 75.36% | 79.10% | 80.56% |
| 2000 | 83.70% | 83.67% | 84.40% | 85.47% |
| 5000 | 86.10% | 86.11% | 87.30% | 87.80% |
| Full | 87.40% | 87.20% | 88.30% | 88.50% |

Penggunaan EDA meningkatkan rata-rata akurasi pada seluruh ukuran training. Peningkatan terbesar terjadi pada ukuran training 500, yaitu sebesar 5.20 poin persentase.

## 7. Eksperimen Tambahan

Eksperimen tambahan dilakukan dengan mengubah learning rate dari 0.001 menjadi 0.0005 pada model BiLSTM dengan EDA menggunakan ukuran training 500.

| Dataset | LR 0.001 | LR 0.0005 | Selisih (pp) |
|---|---:|---:|---:|
| CR | 78.54% | 75.57% | -2.97 |
| PC | 89.07% | 89.22% | +0.16 |
| SST-2 | 77.14% | 77.92% | +0.78 |
| SUBJ | 87.56% | 87.28% | -0.28 |
| TREC | 70.48% | 68.84% | -1.64 |
| Rata-rata | 80.56% | 79.77% | -0.79 |

Penurunan learning rate belum menghasilkan peningkatan rata-rata akurasi. Peningkatan hanya terjadi pada dataset PC dan SST-2.

## 8. Perbedaan dengan Paper

- Dataset diperoleh dari repository AEDA sehingga beberapa jumlah data berbeda dari paper referensi.
- Implementasi menggunakan TensorFlow dan Keras dengan penyesuaian pengelolaan data dan random seed.
- Data validation dipisahkan sebelum proses augmentasi untuk eksperimen EDA.
- Eksperimen reproduksi menggunakan GPU, sedangkan hasil eksperimen tambahan menggunakan CPU karena keterbatasan akses GPU.
- Perbedaan perangkat komputasi menjadi keterbatasan dalam mengisolasi pengaruh perubahan learning rate.

Oleh karena itu, eksperimen ini merupakan reproduksi metode dengan penyesuaian implementasi, bukan reproduksi yang sepenuhnya identik.

## 9. Hasil dan Notebook

- Baseline: 100 percobaan.
- BiLSTM + EDA: 100 percobaan.
- Eksperimen tambahan: 25 percobaan.
- Total: 225 percobaan.

Seluruh hasil eksperimen tersedia pada `results/bilstm/`.

Notebook tersedia pada `notebooks/bilstm_experiments.ipynb`.

Konfigurasi `RUN_TRAINING = False` digunakan untuk membaca hasil eksperimen, menjalankan evaluasi, dan menghasilkan visualisasi tanpa melakukan training ulang.