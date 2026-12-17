# EDA for Text Classification

Tugas Besar Deep Learning - Kelas RB

## Anggota Kelompok

| Nama | NIM |
|---|---|
| Cikal Galih Nur Arifin | 123140109 |
| Aditya Hot Martua Sihite | 123140114 |
| Muhamad Rafi Ilham | 123140173 |
| Bagas Dwi Ajitya | 123140181 |
| Rian Rafael Sangap Tamba | 123140190 |

## Deskripsi

Proyek ini bertujuan mereproduksi metode Easy Data Augmentation (EDA) untuk meningkatkan performa model klasifikasi teks menggunakan CNN dan BiLSTM.

EDA menggunakan empat teknik augmentasi:

- Synonym Replacement (SR)
- Random Insertion (RI)
- Random Swap (RS)
- Random Deletion (RD)

Eksperimen dilakukan dengan membandingkan model tanpa augmentasi (baseline) dan model dengan EDA pada beberapa ukuran data training.

## Paper Referensi

Wei, J., & Zou, K. (2019). EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks.

- Paper: https://aclanthology.org/D19-1670/
- DOI: https://doi.org/10.18653/v1/D19-1670
- Repository: https://github.com/jasonwei20/eda_nlp

## Dataset

| Dataset | Training | Testing | Kelas |
|---|---:|---:|---:|
| CR | 4067 | 451 | 2 |
| PC | 40000 | 5806 | 2 |
| SST-2 | 7791 | 1821 | 2 |
| SUBJ | 9000 | 1000 | 2 |
| TREC | 5452 | 500 | 6 |

Sumber dataset: https://github.com/akkarimi/aeda_nlp/tree/master/data

## Struktur Repository

```text
TubesDL/
├── dataset/
├── notebooks/
├── results/
│   ├── bilstm/
│   ├── cnn/
│   └── eda/
├── src/
├── PAPER_TO_CODE.md
├── requirements.txt
└── README.md
```

## Instalasi

Clone repository:

```bash
git clone https://github.com/Kalll11/TubesDL.git
cd TubesDL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Menjalankan Notebook

Notebook eksperimen tersedia pada folder `notebooks/` dan dapat dijalankan menggunakan Google Colab.

Untuk eksperimen BiLSTM, buka:

`notebooks/bilstm_experiments.ipynb`

Gunakan konfigurasi berikut untuk membaca hasil eksperimen tanpa melakukan training ulang:

```python
RUN_TRAINING = False
```

Untuk menjalankan training, gunakan:

```python
RUN_TRAINING = True
```

Training membutuhkan embedding GloVe 840B dengan dimensi 300. Training EDA dapat melewati seed yang hasilnya sudah tersedia.

## Hasil Eksperimen BiLSTM

| Training Size | Baseline | EDA | Peningkatan (pp) |
|---|---:|---:|---:|
| 500 | 75.36% | 80.56% | +5.20 |
| 2000 | 83.67% | 85.47% | +1.80 |
| 5000 | 86.11% | 87.80% | +1.70 |
| Full | 87.20% | 88.50% | +1.30 |

Hasil menunjukkan bahwa EDA meningkatkan rata-rata akurasi BiLSTM pada seluruh ukuran training, dengan peningkatan terbesar pada ukuran 500.

## Eksperimen Tambahan BiLSTM

Eksperimen tambahan dilakukan dengan mengubah learning rate dari 0.001 menjadi 0.0005 pada ukuran training 500.

| Learning Rate | Rata-rata Akurasi |
|---|---:|
| 0.001 | 80.56% |
| 0.0005 | 79.77% |

Perubahan learning rate belum meningkatkan rata-rata akurasi. Eksperimen awal menggunakan GPU, sedangkan eksperimen tambahan menggunakan CPU sehingga terdapat keterbatasan dalam perbandingan.

## Hasil Eksperimen

Hasil training, evaluasi, dan visualisasi tersedia pada folder `results/`.

Pemetaan metode paper terhadap implementasi kode dapat dilihat pada [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Link Youtube
https://youtu.be/-d66uF50rFc?is=sf227NT4LqZdTsvv
