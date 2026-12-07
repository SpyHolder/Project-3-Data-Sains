"""
Preprocessing Dataset Water Potability untuk Backpropagation Neural Network (BPNN).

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
  7. Simpan data mentah per split (*_raw.csv), data bersih satuan asli (*_clean.csv),
     data siap model z-score (train/val/test.csv), preprocessor.pkl, grafik, dan
     laporan lengkap sebelum vs sesudah preprocessing.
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
if not os.path.exists(RAW_PATH):
    RAW_PATH = os.path.join(BASE_DIR, "water_potability.csv")
OUT_DIR = os.path.join(BASE_DIR, "output_preprocessing")
TARGET = "Potability"
RANDOM_STATE = 42


def compute_iqr_bounds(series: pd.Series) -> dict:
    """Hitung Q1, Q3, IQR, pagar (fence), dan batas whisker dari data non-missing."""
    s = series.dropna()
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    fence_low = q1 - 1.5 * iqr
    fence_high = q3 + 1.5 * iqr
    # Batas = nilai data asli terkecil/terbesar yang masih berada di dalam pagar
    whisker_low = float(s[s >= fence_low].min())
    whisker_high = float(s[s <= fence_high].max())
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
        "data_min": float(s.min()),
        "data_max": float(s.max()),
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
    df_raw = pd.read_csv(RAW_PATH)
    df = df_raw.copy()
    features = [c for c in df.columns if c != TARGET]
    n_awal, n_kolom = df_raw.shape
    missing_awal_total = int(df_raw.isna().sum().sum())
    baris_missing_awal = int(df_raw.isna().any(axis=1).sum())
    print(f"Data mentah: {n_awal} baris, {len(features)} fitur")

    # Cek & catat duplikat
    dup_mask = df.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    df_dup = df[dup_mask].copy()
    df_dup.insert(0, "baris_csv", df_dup.index + 2)
    df_dup.to_csv(os.path.join(OUT_DIR, "data_duplikat_dihapus.csv"), index=False)
    if n_dup:
        df = df.drop_duplicates()
    n_setelah_dup = len(df)
    print(f"Duplikat dihapus: {n_dup}")

    missing = pd.DataFrame({
        "jumlah": df_raw.isnull().sum(),
        "persen": (df_raw.isnull().mean() * 100).round(2),
    })
    missing.to_csv(os.path.join(OUT_DIR, "missing_value_sebelum.csv"))

    # 2. Split stratified 70 / 15 / 15 (pertahankan index asli untuk log baris_csv)
    train_raw, temp_raw = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    val_raw, test_raw = train_test_split(
        temp_raw, test_size=0.50, stratify=temp_raw[TARGET], random_state=RANDOM_STATE
    )
    print(f"Split: train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}")

    train_raw.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "train_raw.csv"), index=False)
    val_raw.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "val_raw.csv"), index=False)
    test_raw.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "test_raw.csv"), index=False)

    # 3. Deteksi outlier IQR pada data training asli (sebelum imputasi)
    report = pd.DataFrame({f: compute_iqr_bounds(train_raw[f]) for f in features}).T
    report.index.name = "fitur"
    report.to_csv(os.path.join(OUT_DIR, "outlier_report.csv"))

    lower = report["batas_bawah"].astype(float)
    upper = report["batas_atas"].astype(float)

    plot_boxplots(
        train_raw, features,
        "Boxplot Data Training Sebelum Penanganan Outlier",
        os.path.join(OUT_DIR, "boxplot_sebelum.png"),
    )

    # 4 & 5. Imputasi median (dari data training) & Clipping outlier (batas whisker training) + log perubahan
    medians = train_raw[features].median()
    log_rows = []
    splits_raw = {"Train": train_raw, "Validasi": val_raw, "Test": test_raw}
    splits_clean = {}

    for nama, split_df in splits_raw.items():
        out = split_df.copy()
        # Log & terapkan imputasi
        na_mask = out[features].isna()
        for c in features:
            for idx in out.index[na_mask[c]]:
                log_rows.append({
                    "split": nama,
                    "baris_csv": int(idx) + 2,
                    "fitur": c,
                    "jenis_perubahan": "Imputasi (missing value)",
                    "nilai_asli": np.nan,
                    "nilai_baru": round(float(medians[c]), 4),
                    "keterangan": "Kosong -> diisi median data train",
                })
        out[features] = out[features].fillna(medians)

        # Log & terapkan clipping ke batas whisker
        for c in features:
            lo, hi = float(lower[c]), float(upper[c])
            low_mask = out[c] < lo
            high_mask = out[c] > hi
            for idx in out.index[low_mask]:
                log_rows.append({
                    "split": nama,
                    "baris_csv": int(idx) + 2,
                    "fitur": c,
                    "jenis_perubahan": "Outlier (clipping)",
                    "nilai_asli": round(float(out.at[idx, c]), 4),
                    "nilai_baru": round(lo, 4),
                    "keterangan": f"< batas bawah whisker ({lo:.4f})",
                })
            for idx in out.index[high_mask]:
                log_rows.append({
                    "split": nama,
                    "baris_csv": int(idx) + 2,
                    "fitur": c,
                    "jenis_perubahan": "Outlier (clipping)",
                    "nilai_asli": round(float(out.at[idx, c]), 4),
                    "nilai_baru": round(hi, 4),
                    "keterangan": f"> batas atas whisker ({hi:.4f})",
                })
        out[features] = out[features].clip(lower=lower, upper=upper, axis=1)
        splits_clean[nama] = out

    train_clean = splits_clean["Train"]
    val_clean = splits_clean["Validasi"]
    test_clean = splits_clean["Test"]

    train_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "train_clean.csv"), index=False)
    val_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "val_clean.csv"), index=False)
    test_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "test_clean.csv"), index=False)

    plot_boxplots(
        train_clean, features,
        "Boxplot Data Training Sesudah Imputasi & Clipping",
        os.path.join(OUT_DIR, "boxplot_sesudah.png"),
    )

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

    # 8. Laporan lengkap sebelum vs sesudah (sinkron dengan batas whisker)
    log_df = pd.DataFrame(log_rows)
    if log_df.empty:
        log_df = pd.DataFrame(columns=[
            "split", "baris_csv", "fitur", "jenis_perubahan",
            "nilai_asli", "nilai_baru", "keterangan",
        ])
    else:
        log_df = log_df.sort_values(["split", "baris_csv", "fitur"]).reset_index(drop=True)
    log_df.to_csv(os.path.join(OUT_DIR, "log_perubahan_nilai.csv"), index=False)

    n_imp = int((log_df["jenis_perubahan"] == "Imputasi (missing value)").sum())
    n_clip = int((log_df["jenis_perubahan"] == "Outlier (clipping)").sum())
    n_akhir = sum(len(v) for v in splits_clean.values())

    ringkasan = pd.DataFrame([
        ["Data awal (file CSV)", n_awal, n_kolom, f"{missing_awal_total} sel kosong pada {baris_missing_awal} baris"],
        ["Hapus duplikat", n_setelah_dup, n_kolom, f"{n_dup} baris duplikat dihapus"],
        ["Split Train / Validasi / Test", n_setelah_dup, n_kolom,
         f"{len(train_clean)} / {len(val_clean)} / {len(test_clean)} baris (stratified 70/15/15)"],
        ["Deteksi outlier IQR (data train asli)", n_akhir, n_kolom,
         "Q1, Q3, IQR & batas whisker dihitung sebelum imputasi (tanpa data leakage)"],
        ["Imputasi missing value (median train)", n_akhir, n_kolom, f"{n_imp} sel diisi, 0 baris dihapus"],
        ["Outlier (clipping ke batas whisker)", n_akhir, n_kolom, f"{n_clip} sel dipotong ke batas whisker, 0 baris dihapus"],
        ["Standardisasi (Z-score)", n_akhir, n_kolom, "Semua nilai fitur diubah skalanya, jumlah baris tetap"],
        ["DATA AKHIR", n_akhir, n_kolom, f"Baris dihapus total = {n_awal - n_akhir}"],
    ], columns=["tahap", "jumlah_baris", "jumlah_kolom", "keterangan"])
    ringkasan.to_csv(os.path.join(OUT_DIR, "ringkasan_preprocessing.csv"), index=False)

    rincian_rows = []
    for nama in ["Train", "Validasi", "Test"]:
        raw_s = splits_raw[nama]
        cln_s = splits_clean[nama]
        sub = log_df[log_df["split"] == nama]
        rincian_rows.append({
            "split": nama,
            "baris_sebelum": len(raw_s),
            "baris_sesudah": len(cln_s),
            "missing_sebelum": int(raw_s[features].isna().sum().sum()),
            "missing_sesudah": int(cln_s[features].isna().sum().sum()),
            "sel_diimputasi": int((sub["jenis_perubahan"] == "Imputasi (missing value)").sum()),
            "sel_outlier_dipotong": int((sub["jenis_perubahan"] == "Outlier (clipping)").sum()),
            "kelas_0": int((cln_s[TARGET] == 0).sum()),
            "kelas_1": int((cln_s[TARGET] == 1).sum()),
        })
    pd.DataFrame(rincian_rows).to_csv(os.path.join(OUT_DIR, "rincian_per_split.csv"), index=False)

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
            "pagar_bawah": round(float(report.loc[c, "pagar_bawah"]), 4),
            "pagar_atas": round(float(report.loc[c, "pagar_atas"]), 4),
            "batas_bawah": round(float(lower[c]), 4),
            "batas_atas": round(float(upper[c]), 4),
        })
    pd.DataFrame(fit_rows).to_csv(os.path.join(OUT_DIR, "ringkasan_per_fitur.csv"), index=False)

    sebelum = pd.concat([splits_raw[k][features] for k in ["Train", "Validasi", "Test"]])
    sesudah = pd.concat([splits_clean[k][features] for k in ["Train", "Validasi", "Test"]])
    stat_rows = []
    for c in features:
        stat_rows.append({
            "fitur": c,
            "jumlah_sebelum": int(sebelum[c].count()),
            "jumlah_sesudah": int(sesudah[c].count()),
            "mean_sebelum": round(float(sebelum[c].mean()), 4),
            "mean_sesudah": round(float(sesudah[c].mean()), 4),
            "std_sebelum": round(float(sebelum[c].std()), 4),
            "std_sesudah": round(float(sesudah[c].std()), 4),
            "min_sebelum": round(float(sebelum[c].min()), 4),
            "min_sesudah": round(float(sesudah[c].min()), 4),
            "max_sebelum": round(float(sebelum[c].max()), 4),
            "max_sesudah": round(float(sesudah[c].max()), 4),
        })
    pd.DataFrame(stat_rows).to_csv(os.path.join(OUT_DIR, "statistik_sebelum_sesudah.csv"), index=False)

    # 9. Grafik distribusi target & korelasi (data training)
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
    print(f"\nSemua output & laporan lengkap disimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()
