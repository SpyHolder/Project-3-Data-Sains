# AquaBPNN — Klasifikasi Kelayakan Air Minum (Backpropagation Neural Network)

Aplikasi web Data Sains untuk **klasifikasi biner kelayakan air minum** (*Water Potability*: Layak Minum vs Tidak Layak Minum) menggunakan **Backpropagation Neural Network (BPNN)** yang dibangun dengan **FastAPI**, **HTML/TailwindCSS**, dan **JavaScript (Chart.js)**.

---

## Fitur Utama

1. **Prediksi Kualitas Air Real-Time**
   - Input 9 parameter kualitas air (`pH`, `Hardness`, `Solids/TDS`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`).
   - Otomatis menerapkan pipeline preprocessing yang identik dengan data training (imputasi median → `StandardScaler`, dengan outlier dipertahankan apa adanya).
   - Dilengkapi 4 tombol sampel uji cepat dari `test.csv`, bar probabilitas, grafik kontribusi/sensitivitas lokal BPNN, dan cek status terhadap standar WHO.
2. **Arsitektur & 4 Eksperimen BPNN**
   - Diagram arsitektur jaringan terbaik (`9 → 32 → 16 → 1 Sigmoid`, aktivasi ReLU, class weight seimbang).
   - Tabel perbandingan 4 skenario eksperimen (Accuracy, Precision, Recall, F1-Score, ROC-AUC).
   - Kurva Loss & Akurasi per epoch interaktif dan Confusion Matrix pada data uji.
3. **Eksplorasi Data & Preprocessing**
   - Statistik pembagian data (70% Training / 15% Validation / 15% Testing), visualisasi distribusi target, korelasi, boxplot sebelum & sesudah penanganan outlier, serta laporan missing value dan outlier lengkap (Q1, Q3, IQR, pagar, batas).
4. **Referensi Fitur & Jurnal Open Access**
   - Rujukan ilmiah dan baku mutu publik (WHO IRIS, US EPA, MDPI, PMC) yang dapat diakses bebas tanpa login institusi.

---

## Preprocessing

Dijalankan oleh `preprocessing.py` dari data mentah `data/water_potability.csv`. Semua parameter (median, batas outlier, scaler) dihitung **hanya dari data training** untuk mencegah data leakage.

1. Cek duplikat (0) dan missing value (`ph` 491, `Sulfate` 781, `Trihalomethanes` 162).
2. Split stratified 70% / 15% / 15% (`random_state=42`) → 2.293 train / 491 val / 492 test.
3. Deteksi outlier metode IQR pada data training **asli (sebelum imputasi)**:
   - IQR = Q3 − Q1; pagar bawah = Q1 − 1,5×IQR; pagar atas = Q3 + 1,5×IQR
   - **Batas bawah = nilai data terkecil yang ≥ pagar bawah**; **batas atas = nilai data terbesar yang ≤ pagar atas** (whisker boxplot)
   - Data di luar batas dianggap outlier.
4. **Kebijakan outlier:** Outlier yang terdeteksi **dipertahankan apa adanya** (0 sel diubah, 0 baris dihapus), karena nilai ekstrem pada parameter kualitas air minum merupakan indikator penting pencemaran (bukan error sensor) dan terbukti meningkatkan performa seluruh model BPNN dibanding clipping.
5. Imputasi missing value dengan median data training.
6. Standardisasi z-score (`StandardScaler` di-fit pada data training).

| Fitur | Q1 | Q3 | IQR | Pagar Bawah | Pagar Atas | Batas Bawah | Batas Atas | Outlier (bawah/atas) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ph | 6,10 | 8,08 | 1,99 | 3,12 | 11,06 | 3,15 | 10,93 | 10 / 20 |
| Hardness | 177,21 | 216,55 | 39,34 | 118,21 | 275,56 | 119,03 | 274,83 | 28 / 34 |
| Solids | 15.379,91 | 27.025,21 | 11.645,29 | −2.088,03 | 44.493,15 | 320,94 | 44.376,19 | 0 / 34 |
| Chloramines | 6,11 | 8,10 | 1,99 | 3,13 | 11,08 | 3,19 | 11,00 | 24 / 25 |
| Sulfate | 307,66 | 361,05 | 53,39 | 227,58 | 441,13 | 229,58 | 440,64 | 16 / 12 |
| Conductivity | 367,04 | 485,10 | 118,05 | 189,96 | 662,18 | 210,32 | 657,57 | 1 / 4 |
| Organic_carbon | 12,07 | 16,48 | 4,42 | 5,44 | 23,11 | 5,51 | 23,11 | 7 / 12 |
| Trihalomethanes | 55,51 | 77,12 | 21,62 | 23,08 | 109,55 | 23,14 | 108,85 | 11 / 12 |
| Turbidity | 3,44 | 4,49 | 1,06 | 1,85 | 6,08 | 1,90 | 6,07 | 7 / 4 |

> Contoh: pagar bawah `Solids` bernilai negatif (−2.088,03), sehingga batas bawahnya adalah nilai `Solids` terkecil di data training, yaitu **320,94**. Artinya `Solids` tidak memiliki outlier bawah.

---

## Ringkasan Hasil 8 Eksperimen BPNN (Perbandingan 2 Skenario Outlier)

Dataset: **Water Potability** (3.276 sampel; 9 fitur numerik; target biner `Potability`). Semua eksperimen dievaluasi pada **Test Set utuh yang sama (492 baris)** agar perbandingan 100% adil:

### Skenario A — Outlier Dipertahankan (2.293 baris train, 0 baris dihapus) ⭐ Direkomendasikan

| Eksperimen | Hidden Layer | Aktivasi | LR / Batch | Best Epoch | Val Acc | Val F1 | Val AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 1 (Baseline 1-HL) | `16` | ReLU | 0.01 / 32 | 3 | 66.60% | 44.22% | 66.36% | 70.12% | 70.27% | 40.62% | 51.49% | 69.19% |
| **Model 2 (2-HL Balanced) ⭐** | **`32–16`** | **ReLU** | **0.005 / 32** | **7** | **60.29%** | **55.98%** | **65.11%** | **61.38%** | **50.40%** | **65.62%** | **57.01%** | **67.84%** |
| Model 3 (3-HL Deep) | `64–32–16` | ReLU | 0.001 / 32 | 20 | 62.12% | 51.31% | 64.39% | 65.24% | 55.50% | 55.21% | 55.35% | 67.72% |
| Model 4 (2-HL Tanh) | `48–24` | Tanh | 0.003 / 16 | 12 | 58.66% | 52.01% | 64.86% | 62.20% | 51.33% | 60.42% | 55.50% | 66.51% |

### Skenario B — Outlier Dihapus pada Training (2.061 baris train, 232 baris / 10,12% dihapus)

| Eksperimen | Hidden Layer | Aktivasi | LR / Batch | Best Epoch | Val Acc | Val F1 | Val AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 1 (Baseline 1-HL) | `16` | ReLU | 0.01 / 32 | 4 | 68.23% | 49.35% | 65.63% | 70.73% | 69.35% | 44.79% | 54.43% | 69.52% |
| Model 2 (2-HL Balanced) | `32–16` | ReLU | 0.005 / 32 | 5 | 59.67% | 54.17% | 62.39% | 58.94% | 48.03% | 63.54% | 54.71% | 65.25% |
| Model 3 (3-HL Deep) | `64–32–16` | ReLU | 0.001 / 32 | 15 | 62.32% | 55.42% | 65.00% | 59.55% | 48.48% | 58.33% | 52.96% | 64.85% |
| **Model 4 (2-HL Tanh) ⭐** | **`48–24`** | **Tanh** | **0.003 / 16** | **25** | **63.14%** | **54.64%** | **66.31%** | **63.01%** | **52.38%** | **57.29%** | **54.73%** | **65.67%** |

> **Kesimpulan Perbandingan:** **Skenario A (Outlier Dipertahankan)** lebih unggul secara keseluruhan — mencapai Test F1-Score tertinggi (**57,01%** vs **54,73%** pada Skenario B) dan ROC-AUC lebih tinggi (**67,84%** vs **65,67%**), sekaligus mempertahankan 232 baris data latih (termasuk 101 sampel kelas minoritas Layak Minum) serta sinyal ekstrem pencemaran air. Kedua skenario dapat dipilih dan dibandingkan langsung secara interaktif di aplikasi web.

---

## Struktur Folder

```text
web_water_potability_bpnn/
├── app.py                   # Backend FastAPI (REST API + static file server)
├── preprocessing.py         # Preprocessing data mentah (split, outlier IQR, imputasi, scaling)
├── bpnn.py                  # Implementasi Backpropagation Neural Network (NumPy)
├── train_bpnn.py            # Script pelatihan & evaluasi 4 eksperimen BPNN
├── requirements.txt         # Daftar dependensi Python
├── data/
│   └── water_potability.csv # Dataset mentah (Kaggle)
├── static/
│   ├── index.html           # Antarmuka web (HTML + TailwindCSS)
│   └── app.js               # Logika frontend & visualisasi Chart.js
├── model_artifacts/
│   ├── best_bpnn_retained.pkl   # Model terbaik Skenario A (Outlier Dipertahankan)
│   ├── best_bpnn_dropped.pkl    # Model terbaik Skenario B (Outlier Dihapus Train)
│   ├── experiment_results.json
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── experiment_comparison.png
│   └── scenario_comparison.png
└── output_preprocessing/
    ├── train_raw.csv, val_raw.csv, test_raw.csv            # data asli hasil split
    ├── train_clean.csv, val_clean.csv, test_clean.csv      # Skenario A satuan asli
    ├── train.csv, val.csv, test.csv                        # Skenario A z-score
    ├── train_drop_clean.csv, train_drop.csv, val_drop.csv, test_drop.csv  # Skenario B
    ├── preprocessor.pkl, preprocessor_drop.pkl
    ├── missing_value_sebelum.csv, outlier_report.csv
    ├── log_perubahan_nilai.csv, ringkasan_*.csv, rincian_per_split.csv, statistik_sebelum_sesudah.csv
    └── distribusi_target.png, korelasi.png, boxplot_sebelum.png, boxplot_sesudah.png, boxplot_sesudah_hapus.png
```

---

## Cara Menjalankan

### 1. Install Dependensi
```bash
pip install -r requirements.txt
```

### 2. (Opsional) Preprocessing & Melatih Ulang 4 Eksperimen BPNN
Hasil preprocessing dan model terbaik sudah tersedia, namun dapat dibuat ulang dengan:
```bash
python preprocessing.py
python train_bpnn.py
```

### 3. Jalankan Server FastAPI
```bash
python -m uvicorn app:app --reload --port 8000
```
Buka browser ke: **http://127.0.0.1:8000**

---

## Referensi Utama (Open Access)

- **Dataset:** Kadiwal, A. (2021). *Water Quality (Water Potability Dataset)*. Kaggle — https://www.kaggle.com/datasets/adityakadiwal/water-potability
- **Teori BPNN:** Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*. Nature, 323, 533–536 — https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf
- **Jurnal Terkait:**
  - *Evaluation of Machine Learning Algorithm on Drinking Water Quality for Better Sustainability*, MDPI Sustainability (2022) — https://doi.org/10.3390/su141811467
  - Patel et al. (2022), *A Machine Learning-Based Water Potability Prediction Model by Using SMOTE and Explainable AI*, Computational Intelligence and Neuroscience — https://doi.org/10.1155/2022/9283293
  - Suleiman et al. (2023), *Comparative Analysis of Machine Learning and Deep Learning Models for Groundwater Potability Classification*, MDPI Engineering Proceedings — https://www.mdpi.com/2673-4592/56/1/249
- **Standar Baku Mutu Air Minum:**
  - WHO (2022), *Guidelines for Drinking-water Quality (4th ed., 1st & 2nd Addenda)* — https://iris.who.int/handle/10665/352581
  - US EPA, *National Primary Drinking Water Regulations* — https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations
