# AquaBPNN — Klasifikasi Kelayakan Air Minum (Backpropagation Neural Network)

Aplikasi web Data Sains untuk **klasifikasi biner kelayakan air minum** (*Water Potability*: Layak Minum vs Tidak Layak Minum) menggunakan **Backpropagation Neural Network (BPNN)** yang dibangun dengan **FastAPI**, **HTML/TailwindCSS**, dan **JavaScript (Chart.js)**.

---

## Fitur Utama

1. **Prediksi Kualitas Air Real-Time**
   - Input 9 parameter kualitas air (`pH`, `Hardness`, `Solids/TDS`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`).
   - Otomatis menerapkan pipeline preprocessing yang identik dengan data training (imputasi median → IQR outlier clipping → `StandardScaler`).
   - Dilengkapi 4 tombol sampel uji cepat dari `test.csv`, bar probabilitas, grafik kontribusi/sensitivitas lokal BPNN, dan cek status terhadap standar WHO.
2. **Arsitektur & 4 Eksperimen BPNN**
   - Diagram arsitektur jaringan terbaik (`9 → 64 → 32 → 16 → 1 Sigmoid`).
   - Tabel perbandingan 4 skenario eksperimen (Accuracy, Precision, Recall, F1-Score, ROC-AUC).
   - Kurva Loss & Akurasi per epoch interaktif dan Confusion Matrix pada data uji.
3. **Eksplorasi Data & Preprocessing**
   - Statistik pembagian data (70% Training / 15% Validation / 15% Testing), visualisasi distribusi target, korelasi, boxplot, serta laporan missing value dan outlier.
4. **Referensi Fitur & Jurnal Open Access**
   - Rujukan ilmiah dan baku mutu publik (WHO IRIS, US EPA, MDPI, PMC) yang dapat diakses bebas tanpa login institusi.

---

## Ringkasan Hasil 4 Eksperimen BPNN

Dataset: **Water Potability** (3.276 sampel; 2.292 train / 492 val / 492 test; 9 fitur numerik; target biner `Potability`).

| Eksperimen | Hidden Layer | Aktivasi | LR / Batch | Best Epoch | Val Acc | Val F1 | Val AUC | Test Acc | Test F1 | Test AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Model 1 (Baseline 1-HL) | `16` | ReLU | 0.01 / 32 | 14 | 64.84% | 46.44% | 67.56% | 67.48% | 51.52% | 69.02% |
| Model 2 (2-HL Balanced) | `32–16` | ReLU | 0.005 / 32 | 8 | 61.18% | 57.08% | 68.90% | 58.54% | 55.26% | 65.06% |
| **Model 3 (3-HL Deep) ⭐** | **`64–32–16`** | **ReLU** | **0.001 / 32** | **43** | **65.65%** | **58.06%** | **70.53%** | **60.57%** | **52.68%** | **65.03%** |
| Model 4 (2-HL Tanh) | `48–24` | Tanh | 0.003 / 16 | 36 | 65.24% | 53.91% | 69.79% | 61.79% | 50.53% | 65.65% |

> **Model 3 (3-HL Deep)** dipilih sebagai model terbaik berdasarkan skor gabungan Validation (50% ROC-AUC + 50% F1-Score) agar tetap seimbang pada dataset dengan distribusi kelas tidak seimbang (61% kelas `0` vs 39% kelas `1`).

---

## Struktur Folder

```text
web_water_potability_bpnn/
├── app.py                   # Backend FastAPI (REST API + static file server)
├── bpnn.py                  # Implementasi Backpropagation Neural Network (NumPy)
├── train_bpnn.py            # Script pelatihan & evaluasi 4 eksperimen BPNN
├── requirements.txt         # Daftar dependensi Python
├── static/
│   ├── index.html           # Antarmuka web (HTML + TailwindCSS)
│   └── app.js               # Logika frontend & visualisasi Chart.js
├── model_artifacts/
│   ├── best_bpnn_model.pkl
│   ├── experiment_results.json
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── experiment_comparison.png
└── output_preprocessing/
    ├── train.csv, val.csv, test.csv
    ├── preprocessor.pkl
    ├── missing_value_sebelum.csv, outlier_report.csv
    └── distribusi_target.png, korelasi.png, boxplot_sebelum.png
```

---

## Cara Menjalankan

### 1. Install Dependensi
```bash
pip install -r requirements.txt
```

### 2. (Opsional) Melatih Ulang 4 Eksperimen BPNN
Model terbaik sudah tersedia di `model_artifacts/best_bpnn_model.pkl`, namun Anda dapat melatih ulang dengan:
```bash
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
