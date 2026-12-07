"""
Preprocessing Dataset Water Potability untuk Backpropagation Neural Network.

Urutan (semua parameter dihitung HANYA dari data training -> tanpa data leakage):
  1. Load data mentah, cek duplikat & missing value
  2. Split stratified 70% train / 15% validation / 15% test
  3. Deteksi outlier metode IQR (Tukey) pada data TRAINING ASLI (sebelum imputasi):
       Q1, Q3, IQR = Q3 - Q1
       Pagar bawah = Q1 - 1.5 * IQR   |   Pagar atas = Q3 + 1.5 * IQR
       Batas bawah = nilai data TERKECIL yang >= pagar bawah   (whisker bawah)
       Batas atas  = nilai data TERBESAR yang <= pagar atas    (whisker atas)
       Outlier     = data < batas bawah  atau  data > batas atas
  4. Imputasi missing value dengan median data training
  5. Penanganan outlier: clipping ke batas bawah / batas atas (whisker)
  6. Standardisasi z-score (StandardScaler di-fit pada data training)
  7. Simpan data mentah per split, data bersih (satuan asli), data siap model (z-score),
     preprocessor, laporan, dan grafik.
"""

import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "water_potability.csv")
OUT_DIR = os.path.join(BASE_DIR, "output_preprocessing")
TARGET = "Potability"
RANDOM_STATE = 42


def compute_iqr_bounds(series: pd.Series) -> dict:
    """Hitung Q1, Q3, IQR, pagar (fence), dan batas whisker dari data non-missing."""
    s = series.dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    fence_low = q1 - 1.5 * iqr
    fence_high = q3 + 1.5 * iqr
    # Batas = nilai data asli terkecil/terbesar yang masih berada di dalam pagar
    whisker_low = s[s >= fence_low].min()
    whisker_high = s[s <= fence_high].max()
    n_low = int((s < whisker_low).sum())
    n_high = int((s > whisker_high).sum())
    return {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "pagar_bawah": fence_low,
        "pagar_atas": fence_high,
        "batas_bawah": whisker_low,
        "batas_atas": whisker_high,
        "data_min": s.min(),
        "data_max": s.max(),
        "outlier_bawah": n_low,
        "outlier_atas": n_high,
        "outlier_train": n_low + n_high,
        "persen_outlier": round((n_low + n_high) / len(s) * 100, 2),
        "n_data_valid": int(len(s)),
    }


def plot_boxplots(df: pd.DataFrame, features: list, title: str, path: str):
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, feat in zip(axes.ravel(), features):
        ax.boxplot(df[feat].dropna(), whis=1.5)
        ax.set_title(feat)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Load data mentah
    df = pd.read_csv(RAW_PATH)
    features = [c for c in df.columns if c != TARGET]
    print(f"Data mentah: {df.shape[0]} baris, {len(features)} fitur")

    n_dup = int(df.duplicated().sum())
    if n_dup:
        df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplikat dihapus: {n_dup}")

    missing = pd.DataFrame({
        "jumlah": df.isnull().sum(),
        "persen": (df.isnull().mean() * 100).round(2),
    })
    missing.to_csv(os.path.join(OUT_DIR, "missing_value_sebelum.csv"))

    # 2. Split stratified 70 / 15 / 15
    train_raw, temp_raw = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    val_raw, test_raw = train_test_split(
        temp_raw, test_size=0.50, stratify=temp_raw[TARGET], random_state=RANDOM_STATE
    )
    train_raw = train_raw.reset_index(drop=True)
    val_raw = val_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)
    print(f"Split: train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}")

    train_raw.to_csv(os.path.join(OUT_DIR, "train_raw.csv"), index=False)
    val_raw.to_csv(os.path.join(OUT_DIR, "val_raw.csv"), index=False)
    test_raw.to_csv(os.path.join(OUT_DIR, "test_raw.csv"), index=False)

    # 3. Deteksi outlier IQR pada data training asli (sebelum imputasi)
    report = pd.DataFrame({f: compute_iqr_bounds(train_raw[f]) for f in features}).T
    report.index.name = "fitur"
    report.to_csv(os.path.join(OUT_DIR, "outlier_report.csv"))

    lower = report["batas_bawah"].astype(float)
    upper = report["batas_atas"].astype(float)

    plot_boxplots(train_raw, features, "Boxplot Data Training Sebelum Penanganan Outlier",
                  os.path.join(OUT_DIR, "boxplot_sebelum.png"))

    # 4. Imputasi median (dari data training)
    medians = train_raw[features].median()

    def transform_clean(split_df: pd.DataFrame) -> pd.DataFrame:
        out = split_df.copy()
        out[features] = out[features].fillna(medians)
        # 5. Clipping outlier ke batas whisker data training
        out[features] = out[features].clip(lower=lower, upper=upper, axis=1)
        return out

    train_clean = transform_clean(train_raw)
    val_clean = transform_clean(val_raw)
    test_clean = transform_clean(test_raw)

    train_clean.to_csv(os.path.join(OUT_DIR, "train_clean.csv"), index=False)
    val_clean.to_csv(os.path.join(OUT_DIR, "val_clean.csv"), index=False)
    test_clean.to_csv(os.path.join(OUT_DIR, "test_clean.csv"), index=False)

    plot_boxplots(train_clean, features, "Boxplot Data Training Sesudah Imputasi & Clipping",
                  os.path.join(OUT_DIR, "boxplot_sesudah.png"))

    # 6. Standardisasi z-score (fit hanya pada training)
    scaler = StandardScaler()
    scaler.fit(train_clean[features])

    def transform_scaled(split_df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(scaler.transform(split_df[features]), columns=features)
        out[TARGET] = split_df[TARGET].values
        return out

    transform_scaled(train_clean).to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    transform_scaled(val_clean).to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    transform_scaled(test_clean).to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

    # 7. Simpan preprocessor (dipakai web app untuk input baru)
    joblib.dump(
        {
            "scaler": scaler,
            "medians": medians,
            "lower": lower,
            "upper": upper,
            "fence_lower": report["pagar_bawah"].astype(float),
            "fence_upper": report["pagar_atas"].astype(float),
            "features": features,
        },
        os.path.join(OUT_DIR, "preprocessor.pkl"),
    )

    # Grafik distribusi target & korelasi (data training)
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(["Tidak Layak (0)", "Layak (1)"], counts.values, color=["#f43f5e", "#10b981"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, f"{v} ({v / counts.sum() * 100:.1f}%)", ha="center")
    ax.set_title("Distribusi Kelas Target (Potability)")
    ax.set_ylabel("Jumlah Sampel")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "distribusi_target.png"), dpi=150)
    plt.close()

    corr = train_clean[features + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax)
    ax.set_title("Matriks Korelasi (Data Training)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "korelasi.png"), dpi=150)
    plt.close()

    pd.set_option("display.width", 200)
    print("\nLaporan outlier (data training asli, sebelum imputasi):")
    print(report[["Q1", "Q3", "IQR", "pagar_bawah", "pagar_atas", "batas_bawah",
                  "batas_atas", "outlier_bawah", "outlier_atas", "outlier_train"]]
          .astype(float).round(2).to_string())
    print(f"\nSemua output disimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()
