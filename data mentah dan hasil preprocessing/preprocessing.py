"""
Preprocessing - Water Potability (Project 3 Data Sains - BPNN)
Alur: load -> cek data -> duplikat -> split (stratified) -> imputasi median
      -> outlier (IQR clipping) -> standardisasi -> simpan
Catatan: imputasi, outlier, dan scaler di-fit HANYA dari data train
         supaya tidak terjadi data leakage.
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ===================== KONFIGURASI =====================
DATA_PATH = "water_potability.csv"
OUT_DIR = "output_preprocessing"
TARGET = "Potability"
RANDOM_STATE = 42
TEST_SIZE = 0.15   # 70% train - 15% val - 15% test
VAL_SIZE = 0.15
# =======================================================

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 1. LOAD & DATA UNDERSTANDING ----------
df = pd.read_csv(DATA_PATH)
print("=== 1. DATA UNDERSTANDING ===")
print("Shape        :", df.shape)
print("\nTipe data:\n", df.dtypes)
print("\nStatistik deskriptif:\n", df.describe().T.round(3))
print("\nDistribusi target:\n", df[TARGET].value_counts())
print("\nProporsi target (%):\n", (df[TARGET].value_counts(normalize=True) * 100).round(2))

# ---------- 2. MISSING VALUE (sebelum) ----------
print("\n=== 2. MISSING VALUE ===")
mv = df.isna().sum()
mv_df = pd.DataFrame({"jumlah": mv, "persen": (mv / len(df) * 100).round(2)})
print(mv_df[mv_df.jumlah > 0])
mv_df.to_csv(f"{OUT_DIR}/missing_value_sebelum.csv")

# ---------- 3. DUPLIKAT ----------
print("\n=== 3. DUPLIKAT ===")
n_dup = df.duplicated().sum()
print("Jumlah duplikat:", n_dup)
df = df.drop_duplicates().reset_index(drop=True)

# ---------- 4. ENCODING ----------
# Semua fitur numerik & target sudah 0/1 -> tidak perlu encoding
print("\n=== 4. ENCODING === tidak diperlukan (semua fitur numerik, target biner 0/1)")

# ---------- 5. SPLIT DATA (stratified) ----------
print("\n=== 5. PEMBAGIAN DATA ===")
X = df.drop(columns=[TARGET])
y = df[TARGET]
features = X.columns.tolist()

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
val_ratio = VAL_SIZE / (1 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=RANDOM_STATE)

for nama, a in [("Train", y_train), ("Validasi", y_val), ("Test", y_test)]:
    print(f"{nama:9}: {len(a):5d} data | kelas 0 = {(a==0).sum()}, kelas 1 = {(a==1).sum()}")

# ---------- 6. IMPUTASI MISSING VALUE (median train) ----------
print("\n=== 6. IMPUTASI (median dari data train) ===")
medians = X_train.median()
print(medians.round(3))
X_train = X_train.fillna(medians)
X_val = X_val.fillna(medians)
X_test = X_test.fillna(medians)
print("Sisa missing:", int(X_train.isna().sum().sum() + X_val.isna().sum().sum() + X_test.isna().sum().sum()))

# ---------- 7. OUTLIER (IQR clipping, batas dari train) ----------
print("\n=== 7. OUTLIER (IQR) ===")
q1, q3 = X_train.quantile(0.25), X_train.quantile(0.75)
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
out_report = pd.DataFrame({
    "batas_bawah": lower, "batas_atas": upper,
    "outlier_train": ((X_train < lower) | (X_train > upper)).sum()})
print(out_report.round(3))
out_report.to_csv(f"{OUT_DIR}/outlier_report.csv")

# boxplot sebelum clipping
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, c in zip(axes.ravel(), features):
    ax.boxplot(X_train[c]); ax.set_title(c)
plt.suptitle("Boxplot Sebelum Penanganan Outlier"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/boxplot_sebelum.png", dpi=150); plt.close()

X_train = X_train.clip(lower, upper, axis=1)
X_val = X_val.clip(lower, upper, axis=1)
X_test = X_test.clip(lower, upper, axis=1)

# ---------- 8. STANDARDISASI (fit di train) ----------
print("\n=== 8. STANDARDISASI (Z-score) ===")
scaler = StandardScaler().fit(X_train)
X_train_s = pd.DataFrame(scaler.transform(X_train), columns=features, index=X_train.index)
X_val_s = pd.DataFrame(scaler.transform(X_val), columns=features, index=X_val.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
print("Mean train (~0):\n", X_train_s.mean().round(3))
print("Std train (~1):\n", X_train_s.std().round(3))

# ---------- 9. VISUALISASI PENDUKUNG ----------
# Distribusi target
plt.figure(figsize=(4, 4))
y.value_counts().sort_index().plot(kind="bar", color=["tomato", "seagreen"])
plt.xticks([0, 1], ["0 (Tidak layak)", "1 (Layak)"], rotation=0)
plt.title("Distribusi Kelas Potability"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/distribusi_target.png", dpi=150); plt.close()

# Korelasi (data train setelah preprocessing)
corr = pd.concat([X_train_s, y_train], axis=1).corr()
plt.figure(figsize=(8, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Matriks Korelasi (Train)"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/korelasi.png", dpi=150); plt.close()

# ---------- 10. SIMPAN HASIL ----------
print("\n=== 10. SIMPAN ===")
pd.concat([X_train_s, y_train], axis=1).to_csv(f"{OUT_DIR}/train.csv", index=False)
pd.concat([X_val_s, y_val], axis=1).to_csv(f"{OUT_DIR}/val.csv", index=False)
pd.concat([X_test_s, y_test], axis=1).to_csv(f"{OUT_DIR}/test.csv", index=False)
joblib.dump({"scaler": scaler, "medians": medians, "lower": lower,
             "upper": upper, "features": features}, f"{OUT_DIR}/preprocessor.pkl")
print(f"Selesai. Semua file ada di folder '{OUT_DIR}/'")