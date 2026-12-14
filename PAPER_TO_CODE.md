# Paper-to-Code Mapping

## 1. Referensi Paper

Wei, Jason, dan Kai Zou. (2019). **EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks**. Proceedings of EMNLP-IJCNLP 2019, halaman 6382–6388.

- Paper: https://aclanthology.org/D19-1670/
- DOI: https://doi.org/10.18653/v1/D19-1670
- Kode referensi EDA: https://github.com/jasonwei20/eda_nlp

## 2. Pemetaan Metode ke Kode

| Bagian paper / metode | Implementasi repository | Keterangan |
|---|---|---|
| Section 2 — Synonym Replacement | `src/eda.py::synonym_replacement` | Mengganti kata non-stopword dengan sinonim WordNet. |
| Section 2 — Random Insertion | `src/eda.py::random_insertion` | Menyisipkan sinonim pada posisi acak. |
| Section 2 — Random Swap | `src/eda.py::random_swap` | Menukar posisi dua kata. |
| Section 2 — Random Deletion | `src/eda.py::random_deletion` | Menghapus kata dengan probabilitas `p`. |
| Section 2 — EDA pipeline | `src/eda.py::eda` | Menghasilkan kalimat sintetis dan mengembalikan kalimat asli. |
| Section 3.1 — Benchmark datasets | `src/preprocessing.py` | Membersihkan lima dataset dan menyimpan hasil di `dataset/processed/`. |
| Text representation | `src/embedding.py` | Membaca data berlabel, membangun vocabulary, memuat GloVe 300d, dan mengodekan teks. |
| Section 3.2 — Recurrent model | `src/lstm.py` | Model kelompok berupa dua lapisan Bidirectional LSTM. |
| Section 3.2 — CNN model | `src/cnn.py::build_cnn` | Conv1D 128 filter, kernel 5, global max pooling, Dense 20, dan softmax. |
| Baseline BiLSTM | `src/train_lstm.py` | Training tanpa augmentasi. |
| BiLSTM + EDA | `src/train_lstm_eda.py` | Training dengan data EDA dan validation original. |
| Baseline CNN | `src/train_cnn.py::train_baseline` | Training CNN tanpa augmentasi. |
| CNN + EDA | `src/train_cnn.py::train_eda` | Training CNN dengan data EDA. |
| EDA generation | `notebooks/eda_augmented.ipynb` | Menghasilkan augmented dataset per dataset, ukuran, dan seed. |
| BiLSTM experiments | `notebooks/bilstm_experiments.ipynb` | Evaluasi baseline, EDA, dan perubahan learning rate. |
| CNN baseline | `notebooks/cnn_experiments.ipynb` | Menjalankan eksperimen baseline CNN. |
| CNN + EDA | `notebooks/cnn_eda_experiments.ipynb` | Menjalankan eksperimen CNN dengan augmented dataset. |
| CNN additional experiment | `src/cnn.py::build_multifilter_cnn`, `src/train_cnn.py::train_additional_multifilter_eda` | CNN multi-filter dengan dropout. |
| CNN additional notebook | `notebooks/cnn_additional_experiment.ipynb` | Menjalankan 25 training tambahan. |

## 3. Dataset dan Representasi

Dataset berasal dari repository https://github.com/akkarimi/aeda_nlp/tree/master/data. Repository tersebut digunakan sebagai sumber dataset, bukan sebagai sumber algoritma augmentasi.

| Dataset | Train | Test | Kelas | Panjang input |
|---|---:|---:|---:|---:|
| CR | 4.067 | 451 | 2 | 50 |
| PC | 40.000 | 5.806 | 2 | 25 |
| SST-2 | 7.791 | 1.821 | 2 | 50 |
| SUBJ | 9.000 | 1.000 | 2 | 40 |
| TREC | 5.452 | 500 | 6 | 25 |

Teks dibersihkan dengan lowercase dan penghapusan karakter selain huruf a–z dan spasi. Representasi kata menggunakan GloVe 840B 300d. Vektor dipakai sebagai input numerik dan tidak dioptimasi sebagai layer embedding trainable dalam model.

## 4. Protokol Eksperimen

- Training sizes: 500, 2.000, 5.000, dan seluruh data (*full*).
- Random seeds: 10, 11, 12, 13, 14.
- Setiap ukuran dan seed dipilih dengan `np.random.default_rng(seed).permutation(n)`.
- Validation: 10% dari subset terpilih. Untuk EDA, validation dipisahkan sebelum augmentasi dan disimpan sebagai `validation_original.txt`.
- Test set tidak diaugmentasi.
- Jika jumlah data tersedia lebih kecil daripada ukuran yang diminta, seluruh data digunakan. CR memiliki 4.067 baris training, sehingga kondisi 5.000 dan full sama-sama menggunakan seluruh data.

### Parameter EDA

Parameter merujuk Table 3 paper:

| Ukuran training | Alpha | `n_aug` |
|---:|---:|---:|
| 500 | 0,05 | 16 |
| 2.000 | 0,05 | 8 |
| 5.000 | 0,1 | 4 |
| Full / lebih besar | 0,1 | 4 |

Untuk SR, RI, dan RS, banyak perubahan kata dihitung dari alpha dan panjang kalimat. Untuk RD, alpha digunakan sebagai probabilitas penghapusan. Implementasi membentuk kandidat dari empat teknik, mengacak hasil, lalu membatasi jumlah kalimat sintetis sesuai `n_aug`.

## 5. Arsitektur Model

### 5.1 BiLSTM

Implementasi pada `src/lstm.py`:

| Layer | Konfigurasi |
|---|---|
| Input | Sequence embedding 300 dimensi |
| Bidirectional LSTM | 64 unit, `return_sequences=True` |
| Dropout | 0,5 |
| Bidirectional LSTM | 32 unit |
| Dropout | 0,5 |
| Dense | 20 unit, ReLU |
| Output | Softmax sesuai jumlah kelas |

Paper menyebut model recurrent sebagai LSTM-RNN. Model kelompok menggunakan dua lapisan Bidirectional LSTM. Oleh karena itu, model ini merupakan adaptasi recurrent model, bukan implementasi arsitektur yang identik dengan LSTM-RNN pada paper.

### 5.2 CNN

Implementasi utama pada `src/cnn.py::build_cnn`:

| Layer | Konfigurasi |
|---|---|
| Input | Sequence embedding 300 dimensi |
| Conv1D | 128 filter, kernel size 5, ReLU |
| GlobalMaxPooling1D | Pooling maksimum sepanjang sequence |
| Dense | 20 unit, ReLU |
| Output | Softmax sesuai jumlah kelas |

## 6. Konfigurasi Training

| Parameter | Nilai |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Learning rate utama | 0,001 |
| Loss | Categorical cross-entropy |
| Batch size | 1.024 |
| Maksimum epoch | 100.000 |
| Early stopping | Monitor `val_loss`, patience 3 |
| Seed | 10–14 |
| Evaluasi tersimpan | Accuracy dan loss pada test set |

Baseline memakai `validation_split=0.1`. Training EDA memakai validation original yang sudah dipisahkan pada tahap generation, sehingga model menerima `validation_data` secara eksplisit. Hasil summary menyimpan mean dan population standard deviation accuracy dari lima seed.

## 7. Hasil Reproduksi

Angka paper diambil dari Table 2. Hasil kelompok adalah rata-rata dari lima mean dataset, dengan lima seed pada setiap konfigurasi.

### 7.1 BiLSTM dibandingkan dengan referensi RNN paper

| Training size | RNN paper | Baseline kelompok | +EDA paper | +EDA kelompok |
|---:|---:|---:|---:|---:|
| 500 | 75,3% | 75,36% | 79,1% | 80,56% |
| 2.000 | 83,7% | 83,67% | 84,4% | 85,47% |
| 5.000 | 86,1% | 86,11% | 87,3% | 87,80% |
| Full | 87,4% | 87,20% | 88,3% | 88,50% |

**Catatan:** perbandingan BiLSTM dengan RNN paper adalah referensi terdekat untuk memenuhi evaluasi target, tetapi arsitektur kelompok berbeda karena menggunakan Bidirectional LSTM.

### 7.2 CNN

| Training size | CNN paper | Baseline kelompok | +EDA paper | +EDA kelompok |
|---:|---:|---:|---:|---:|
| 500 | 78,6% | 78,85% | 80,7% | 81,86% |
| 2.000 | 85,6% | 85,93% | 86,4% | 86,54% |
| 5.000 | 87,7% | 87,84% | 88,3% | 88,35% |
| Full | 88,3% | 88,23% | 88,8% | 89,04% |

### 7.3 Pencapaian terhadap angka referensi paper

Pencapaian dihitung dengan rumus:

`pencapaian = hasil kelompok / angka paper × 100%`.

Seluruh rata-rata pada tabel komparasi mencapai lebih dari 95% dari angka referensi. Untuk BiLSTM, angka referensinya adalah RNN/LSTM-RNN pada paper sehingga hasil ini tidak boleh ditafsirkan sebagai bukti arsitektur yang identik.

File detail tersedia pada `results/final/paper_attainment.csv`.

## 8. Eksperimen Tambahan

### 8.1 BiLSTM: perubahan learning rate

Eksperimen menggunakan BiLSTM + EDA pada training size 500 untuk lima dataset dan lima seed. Learning rate diubah dari 0,001 menjadi 0,0005.

| Dataset | LR 0,001 | LR 0,0005 | Selisih (pp) |
|---|---:|---:|---:|
| CR | 78,54% | 75,57% | -2,97 |
| PC | 89,07% | 89,22% | +0,16 |
| SST-2 | 77,14% | 77,92% | +0,78 |
| SUBJ | 87,56% | 87,28% | -0,28 |
| TREC | 70,48% | 68,84% | -1,64 |
| **Rata-rata** | **80,56%** | **79,77%** | **-0,79** |

Notebook mencatat eksperimen utama memakai GPU T4, sedangkan eksperimen learning-rate tambahan memakai CPU. Perbedaan perangkat ini menjadi faktor pembaur sehingga hasil tidak mengisolasi pengaruh learning rate saja.

### 8.2 CNN: multi-filter + dropout

Eksperimen menggunakan data EDA ukuran 500. Arsitektur tambahan memiliki cabang Conv1D kernel 3, 4, dan 5 dengan 128 filter per cabang, hasil pooling digabungkan, kemudian dropout 0,5, Dense 20, dan softmax.

| Dataset | Single-filter + EDA | Multi-filter + EDA | Selisih (pp) |
|---|---:|---:|---:|
| CR | 78,63% | 78,58% | -0,04 |
| PC | 87,77% | 88,04% | +0,27 |
| SST-2 | 78,73% | 78,47% | -0,25 |
| SUBJ | 88,14% | 88,10% | -0,04 |
| TREC | 76,04% | 76,00% | -0,04 |
| **Rata-rata** | **81,86%** | **81,84%** | **-0,02** |

Eksperimen multi-filter yang diuji belum meningkatkan rata-rata accuracy. Hasil ini terbatas pada ukuran training 500 dan tidak dapat digeneralisasi ke ukuran lain.

## 9. Jumlah Eksekusi Training

| Eksperimen | Konfigurasi | Jumlah training |
|---|---:|---:|
| BiLSTM baseline | 5 dataset × 4 ukuran × 5 seed | 100 |
| BiLSTM + EDA | 5 dataset × 4 ukuran × 5 seed | 100 |
| BiLSTM learning-rate tambahan | 5 dataset × 1 ukuran × 5 seed | 25 |
| CNN baseline | 5 dataset × 4 ukuran × 5 seed | 100 |
| CNN + EDA | 5 dataset × 4 ukuran × 5 seed | 100 |
| CNN multi-filter tambahan | 5 dataset × 1 ukuran × 5 seed | 25 |
| **Total** | | **450** |

Generation augmented dataset merupakan 100 konfigurasi tambahan (5 dataset × 4 ukuran × 5 seed), bukan training model.

## 10. Deviasi dan Keterbatasan

1. Dataset berasal dari repository AEDA. Split dan jumlah sampel tidak identik dengan split paper EDA.
2. Audit teks pada processed split menemukan teks train–test yang sama: CR 4 baris test, PC 918, SST-2 2, SUBJ 2, dan TREC 12. Terdapat pula baris test dengan label yang tidak ditemukan untuk teks sama pada train: PC 27 baris dan TREC 1 baris. Ini merupakan potensi data leakage.
3. Model recurrent kelompok berupa BiLSTM, bukan LSTM-RNN yang dijelaskan paper.
4. Proyek menggunakan GloVe 840B 300d sebagai representasi untuk kedua model. Detail representasi kata dan preprocessing perlu dibedakan dari detail eksperimen paper.
5. Metrik yang tersedia pada ringkasan hasil adalah accuracy dan loss; macro-F1 tidak dihitung pada eksperimen yang tersimpan.
6. Eksperimen tambahan hanya dilakukan pada training size 500.
7. CR `5000` dan `full` sama-sama memakai 4.067 contoh aktual. Perbandingan untuk dua label ukuran itu harus dibaca dengan catatan tersebut.
8. Perbandingan learning rate BiLSTM memiliki perbedaan perangkat (GPU T4 dan CPU), sehingga ada faktor pembaur.

## 11. Artefak Evaluasi

- `results/bilstm/baseline_vs_eda.csv`
- `results/cnn/baseline_vs_eda.csv`
- `results/final/model_comparison_by_dataset.csv`
- `results/final/model_comparison_overall.csv`
- `results/final/additional_experiment_comparison.csv`
- `results/final/paper_attainment.csv`
- `results/final/EXPERIMENT_ANALYSIS.md`
- Seluruh grafik komparasi berada di `results/final/`.

Tabel dan grafik dapat dibuat ulang menggunakan:

```bash
python scripts/build_final_artifacts.py
```
