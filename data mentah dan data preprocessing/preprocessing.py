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
df_raw = pd.read_csv(DATA_PATH)
df = df_raw.copy()
print("=== 1. DATA UNDERSTANDING ===")
print("Shape        :", df.shape)
print("\nTipe data:\n", df.dtypes)
print("\nStatistik deskriptif:\n", df.describe().T.round(3))
print("\nDistribusi target:\n", df[TARGET].value_counts())
print("\nProporsi target (%):\n", (df[TARGET].value_counts(normalize=True) * 100).round(2))

n_awal = len(df_raw)
n_kolom = df_raw.shape[1]
missing_awal_total = int(df_raw.isna().sum().sum())
baris_missing_awal = int(df_raw.isna().any(axis=1).sum())

# ---------- 2. MISSING VALUE (sebelum) ----------
print("\n=== 2. MISSING VALUE ===")
mv = df.isna().sum()
mv_df = pd.DataFrame({"jumlah": mv, "persen": (mv / len(df) * 100).round(2)})
print(mv_df[mv_df.jumlah > 0])
mv_df.to_csv(f"{OUT_DIR}/missing_value_sebelum.csv")

# ---------- 3. DUPLIKAT ----------
print("\n=== 3. DUPLIKAT ===")
dup_mask = df.duplicated(keep="first")
n_dup = int(dup_mask.sum())
print("Jumlah duplikat:", n_dup)
# Catatan baris yang dihapus (jika ada). Nomor baris = nomor baris di file CSV asli (header = baris 1)
df_dup = df[dup_mask].copy()
df_dup.insert(0, "baris_csv", df_dup.index + 2)
df_dup.to_csv(f"{OUT_DIR}/data_duplikat_dihapus.csv", index=False)
df = df.drop_duplicates()          # index asli dipertahankan (untuk pelacakan baris)
n_setelah_dup = len(df)

# ---------- 4. ENCODING ----------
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

splits = {"Train": (X_train, y_train), "Validasi": (X_val, y_val), "Test": (X_test, y_test)}
# simpan salinan data asli per split (untuk log perubahan & statistik "sebelum")
orig = {k: v[0].copy() for k, v in splits.items()}
log_rows = []   # catatan setiap nilai yang diubah

# ---------- 6. IMPUTASI MISSING VALUE (median train) ----------
print("\n=== 6. IMPUTASI (median dari data train) ===")
medians = X_train.median()
print(medians.round(3))
for nama, Xs in [("Train", X_train), ("Validasi", X_val), ("Test", X_test)]:
    mask = Xs.isna()
    for c in features:
        for idx in Xs.index[mask[c]]:
            log_rows.append({"split": nama, "baris_csv": idx + 2, "fitur": c,
                             "jenis_perubahan": "Imputasi (missing value)",
                             "nilai_asli": np.nan, "nilai_baru": round(float(medians[c]), 4),
                             "keterangan": "Kosong -> diisi median data train"})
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

for nama, Xs in [("Train", X_train), ("Validasi", X_val), ("Test", X_test)]:
    for c in features:
        bawah = Xs[c] < lower[c]
        atas = Xs[c] > upper[c]
        for idx in Xs.index[bawah]:
            log_rows.append({"split": nama, "baris_csv": idx + 2, "fitur": c,
                             "jenis_perubahan": "Outlier (clipping)",
                             "nilai_asli": round(float(Xs.at[idx, c]), 4),
                             "nilai_baru": round(float(lower[c]), 4),
                             "keterangan": "Di bawah batas bawah IQR -> dipotong ke batas bawah"})
        for idx in Xs.index[atas]:
            log_rows.append({"split": nama, "baris_csv": idx + 2, "fitur": c,
                             "jenis_perubahan": "Outlier (clipping)",
                             "nilai_asli": round(float(Xs.at[idx, c]), 4),
                             "nilai_baru": round(float(upper[c]), 4),
                             "keterangan": "Di atas batas atas IQR -> dipotong ke batas atas"})

X_train = X_train.clip(lower, upper, axis=1)
X_val = X_val.clip(lower, upper, axis=1)
X_test = X_test.clip(lower, upper, axis=1)

# boxplot sesudah clipping
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, c in zip(axes.ravel(), features):
    ax.boxplot(X_train[c]); ax.set_title(c)
plt.suptitle("Boxplot Sesudah Penanganan Outlier (Train)"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/boxplot_sesudah.png", dpi=150); plt.close()

# ---------- 8. STANDARDISASI (fit di train) ----------
print("\n=== 8. STANDARDISASI (Z-score) ===")
scaler = StandardScaler().fit(X_train)
X_train_s = pd.DataFrame(scaler.transform(X_train), columns=features, index=X_train.index)
X_val_s = pd.DataFrame(scaler.transform(X_val), columns=features, index=X_val.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
print("Mean train (~0):\n", X_train_s.mean().round(3))
print("Std train (~1):\n", X_train_s.std().round(3))

# ---------- 9. VISUALISASI PENDUKUNG ----------
plt.figure(figsize=(4, 4))
y.value_counts().sort_index().plot(kind="bar", color=["tomato", "seagreen"])
plt.xticks([0, 1], ["0 (Tidak layak)", "1 (Layak)"], rotation=0)
plt.title("Distribusi Kelas Potability"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/distribusi_target.png", dpi=150); plt.close()

corr = pd.concat([X_train_s, y_train], axis=1).corr()
plt.figure(figsize=(8, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Matriks Korelasi (Train)"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/korelasi.png", dpi=150); plt.close()

# ---------- 10. LAPORAN SEBELUM vs SESUDAH ----------
print("\n=== 10. LAPORAN SEBELUM vs SESUDAH ===")
log_df = pd.DataFrame(log_rows)
if log_df.empty:
    log_df = pd.DataFrame(columns=["split", "baris_csv", "fitur", "jenis_perubahan",
                                   "nilai_asli", "nilai_baru", "keterangan"])
log_df = log_df.sort_values(["split", "baris_csv", "fitur"]).reset_index(drop=True)
log_df.to_csv(f"{OUT_DIR}/log_perubahan_nilai.csv", index=False)

final = {"Train": (X_train, y_train), "Validasi": (X_val, y_val), "Test": (X_test, y_test)}

# (a) Ringkasan per tahap
n_imp = int((log_df["jenis_perubahan"] == "Imputasi (missing value)").sum())
n_clip = int((log_df["jenis_perubahan"] == "Outlier (clipping)").sum())
n_akhir = sum(len(v[0]) for v in final.values())
ringkasan = pd.DataFrame([
    ["Data awal (file CSV)", n_awal, n_kolom, f"{missing_awal_total} sel kosong pada {baris_missing_awal} baris"],
    ["Hapus duplikat", n_setelah_dup, n_kolom, f"{n_dup} baris duplikat dihapus"],
    ["Split Train / Validasi / Test", n_setelah_dup, n_kolom,
     f"{len(X_train)} / {len(X_val)} / {len(X_test)} baris (stratified 70/15/15)"],
    ["Imputasi missing value (median train)", n_akhir, n_kolom, f"{n_imp} sel diisi, 0 baris dihapus"],
    ["Outlier (IQR clipping)", n_akhir, n_kolom, f"{n_clip} sel dipotong ke batas IQR, 0 baris dihapus"],
    ["Standardisasi (Z-score)", n_akhir, n_kolom, "Semua nilai fitur diubah skalanya, jumlah baris tetap"],
    ["DATA AKHIR", n_akhir, n_kolom, f"Baris dihapus total = {n_awal - n_akhir}"],
], columns=["tahap", "jumlah_baris", "jumlah_kolom", "keterangan"])
ringkasan.to_csv(f"{OUT_DIR}/ringkasan_preprocessing.csv", index=False)
print(ringkasan.to_string(index=False))

# (b) Rincian per split
rows = []
for nama, (Xf, yf) in final.items():
    sub = log_df[log_df["split"] == nama]
    rows.append({
        "split": nama,
        "baris_sebelum": len(orig[nama]), "baris_sesudah": len(Xf),
        "missing_sebelum": int(orig[nama].isna().sum().sum()), "missing_sesudah": int(Xf.isna().sum().sum()),
        "sel_diimputasi": int((sub["jenis_perubahan"] == "Imputasi (missing value)").sum()),
        "sel_outlier_dipotong": int((sub["jenis_perubahan"] == "Outlier (clipping)").sum()),
        "kelas_0": int((yf == 0).sum()), "kelas_1": int((yf == 1).sum())})
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/rincian_per_split.csv", index=False)
print("\n", pd.DataFrame(rows).to_string(index=False))

# (c) Per fitur: missing & outlier sebelum -> sesudah
fit_rows = []
for c in features:
    sub = log_df[log_df["fitur"] == c]
    fit_rows.append({
        "fitur": c,
        "missing_sebelum": int(df_raw[c].isna().sum()),
        "missing_sesudah": 0,
        "nilai_diimputasi": int((sub["jenis_perubahan"] == "Imputasi (missing value)").sum()),
        "median_pengisi": round(float(medians[c]), 4),
        "outlier_dipotong": int((sub["jenis_perubahan"] == "Outlier (clipping)").sum()),
        "batas_bawah": round(float(lower[c]), 4), "batas_atas": round(float(upper[c]), 4)})
pd.DataFrame(fit_rows).to_csv(f"{OUT_DIR}/ringkasan_per_fitur.csv", index=False)

# (d) Statistik sebelum vs sesudah (satuan asli, seluruh data)
sebelum = pd.concat(orig.values())
sesudah = pd.concat([v[0] for v in final.values()])
stat_rows = []
for c in features:
    stat_rows.append({
        "fitur": c,
        "jumlah_sebelum": int(sebelum[c].count()), "jumlah_sesudah": int(sesudah[c].count()),
        "mean_sebelum": round(float(sebelum[c].mean()), 4), "mean_sesudah": round(float(sesudah[c].mean()), 4),
        "std_sebelum": round(float(sebelum[c].std()), 4), "std_sesudah": round(float(sesudah[c].std()), 4),
        "min_sebelum": round(float(sebelum[c].min()), 4), "min_sesudah": round(float(sesudah[c].min()), 4),
        "max_sebelum": round(float(sebelum[c].max()), 4), "max_sesudah": round(float(sesudah[c].max()), 4)})
pd.DataFrame(stat_rows).to_csv(f"{OUT_DIR}/statistik_sebelum_sesudah.csv", index=False)

# ---------- 11. SIMPAN HASIL ----------
print("\n=== 11. SIMPAN ===")
pd.concat([X_train_s, y_train], axis=1).to_csv(f"{OUT_DIR}/train.csv", index=False)
pd.concat([X_val_s, y_val], axis=1).to_csv(f"{OUT_DIR}/val.csv", index=False)
pd.concat([X_test_s, y_test], axis=1).to_csv(f"{OUT_DIR}/test.csv", index=False)
joblib.dump({"scaler": scaler, "medians": medians, "lower": lower,
             "upper": upper, "features": features}, f"{OUT_DIR}/preprocessor.pkl")
print(f"Selesai. Semua file ada di folder '{OUT_DIR}/'")
