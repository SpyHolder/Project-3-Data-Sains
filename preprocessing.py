"""
Preprocessing Dataset Water Potability untuk Backpropagation Neural Network (BPNN)
dengan 2 Skenario Penanganan Outlier untuk Perbandingan Eksperimen:
  - Skenario A (retained) : Outlier dideteksi namun DIPERTAHANKAN apa adanya (2.293 train)
  - Skenario B (dropped)  : Baris outlier DIHAPUS hanya pada data training (2.061 train;
                            validasi 491 & test 492 tetap utuh agar evaluasi adil)

Semua parameter (Q1, Q3, IQR, batas whisker, median, StandardScaler) dihitung HANYA
dari data training sehingga bebas data leakage.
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


def outlier_row_mask(df: pd.DataFrame, features: list, lower: pd.Series, upper: pd.Series) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for c in features:
        mask |= (df[c] < float(lower[c])) | (df[c] > float(upper[c]))
    return mask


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

    missing = pd.DataFrame({
        "jumlah": df_raw.isnull().sum(),
        "persen": (df_raw.isnull().mean() * 100).round(2),
    })
    missing.to_csv(os.path.join(OUT_DIR, "missing_value_sebelum.csv"))

    # 2. Split stratified 70 / 15 / 15
    train_raw, temp_raw = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    val_raw, test_raw = train_test_split(
        temp_raw, test_size=0.50, stratify=temp_raw[TARGET], random_state=RANDOM_STATE
    )
    print(f"Split awal: train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}")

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
        "Boxplot Data Training Asli (Deteksi Outlier IQR — Sebelum Imputasi)",
        os.path.join(OUT_DIR, "boxplot_sebelum.png"),
    )

    # =========================================================================
    # SKENARIO A: OUTLIER DIPERTAHANKAN (RETAINED — 2.293 baris train)
    # =========================================================================
    medians_ret = train_raw[features].median()
    log_rows = []
    splits_raw = {"Train": train_raw, "Validasi": val_raw, "Test": test_raw}
    splits_clean = {}
    outlier_cells_per_split = {}
    outlier_rows_per_split = {}
    outlier_cells_per_feat = {c: 0 for c in features}

    for nama, split_df in splits_raw.items():
        out = split_df.copy()
        row_mask = outlier_row_mask(out, features, lower, upper)
        outlier_rows_per_split[nama] = int(row_mask.sum())

        split_cell_cnt = 0
        for c in features:
            lo, hi = float(lower[c]), float(upper[c])
            s_valid = out[c].dropna()
            cnt = int(((s_valid < lo) | (s_valid > hi)).sum())
            split_cell_cnt += cnt
            outlier_cells_per_feat[c] += cnt
        outlier_cells_per_split[nama] = split_cell_cnt

        na_mask = out[features].isna()
        for c in features:
            for idx in out.index[na_mask[c]]:
                log_rows.append({
                    "split": nama,
                    "baris_csv": int(idx) + 2,
                    "fitur": c,
                    "jenis_perubahan": "Imputasi (missing value)",
                    "nilai_asli": np.nan,
                    "nilai_baru": round(float(medians_ret[c]), 4),
                    "keterangan": "Kosong -> diisi median data train",
                })
        out[features] = out[features].fillna(medians_ret)
        splits_clean[nama] = out

    train_clean = splits_clean["Train"]
    val_clean = splits_clean["Validasi"]
    test_clean = splits_clean["Test"]

    train_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "train_clean.csv"), index=False)
    val_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "val_clean.csv"), index=False)
    test_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "test_clean.csv"), index=False)

    plot_boxplots(
        train_clean, features,
        "Skenario A: Boxplot Data Training (Outlier Dipertahankan — 2.293 baris)",
        os.path.join(OUT_DIR, "boxplot_sesudah.png"),
    )

    scaler_ret = StandardScaler().fit(train_clean[features])

    def scale_df(df_in: pd.DataFrame, sc: StandardScaler) -> pd.DataFrame:
        out = pd.DataFrame(sc.transform(df_in[features]), columns=features)
        out[TARGET] = df_in[TARGET].values
        return out

    scale_df(train_clean, scaler_ret).to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    scale_df(val_clean, scaler_ret).to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    scale_df(test_clean, scaler_ret).to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

    joblib.dump(
        {
            "scaler": scaler_ret,
            "medians": medians_ret,
            "lower": lower,
            "upper": upper,
            "fence_lower": report["pagar_bawah"].astype(float),
            "fence_upper": report["pagar_atas"].astype(float),
            "outlier_policy": "retained",
            "train_rows": int(len(train_clean)),
            "removed_train_rows": 0,
            "features": features,
        },
        os.path.join(OUT_DIR, "preprocessor.pkl"),
    )

    # =========================================================================
    # SKENARIO B: BARIS OUTLIER DIHAPUS DI TRAINING (DROPPED — 2.061 baris train)
    # Validasi (491) & Test (492) TETAP UTUH agar perbandingan adil!
    # =========================================================================
    train_out_mask = outlier_row_mask(train_raw, features, lower, upper)
    train_drop_raw = train_raw.loc[~train_out_mask].copy()
    n_removed_train = int(train_out_mask.sum())
    removed_class_dist = {str(k): int(v) for k, v in train_raw.loc[train_out_mask, TARGET].value_counts().items()}

    medians_drop = train_drop_raw[features].median()
    train_drop_clean = train_drop_raw.copy()
    val_drop_clean = val_raw.copy()
    test_drop_clean = test_raw.copy()
    train_drop_clean[features] = train_drop_clean[features].fillna(medians_drop)
    val_drop_clean[features] = val_drop_clean[features].fillna(medians_drop)
    test_drop_clean[features] = test_drop_clean[features].fillna(medians_drop)

    train_drop_clean.reset_index(drop=True).to_csv(os.path.join(OUT_DIR, "train_drop_clean.csv"), index=False)

    plot_boxplots(
        train_drop_clean, features,
        f"Skenario B: Boxplot Data Training (Outlier Dihapus — {len(train_drop_clean)} baris)",
        os.path.join(OUT_DIR, "boxplot_sesudah_hapus.png"),
    )

    scaler_drop = StandardScaler().fit(train_drop_clean[features])
    scale_df(train_drop_clean, scaler_drop).to_csv(os.path.join(OUT_DIR, "train_drop.csv"), index=False)
    scale_df(val_drop_clean, scaler_drop).to_csv(os.path.join(OUT_DIR, "val_drop.csv"), index=False)
    scale_df(test_drop_clean, scaler_drop).to_csv(os.path.join(OUT_DIR, "test_drop.csv"), index=False)

    joblib.dump(
        {
            "scaler": scaler_drop,
            "medians": medians_drop,
            "lower": lower,
            "upper": upper,
            "fence_lower": report["pagar_bawah"].astype(float),
            "fence_upper": report["pagar_atas"].astype(float),
            "outlier_policy": "dropped_train",
            "train_rows": int(len(train_drop_clean)),
            "removed_train_rows": n_removed_train,
            "removed_class_distribution": removed_class_dist,
            "features": features,
        },
        os.path.join(OUT_DIR, "preprocessor_drop.pkl"),
    )

    # =========================================================================
    # LAPORAN LENGKAP & VISUALISASI
    # =========================================================================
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
    n_out_cells_total = sum(outlier_cells_per_split.values())
    n_out_rows_total = sum(outlier_rows_per_split.values())

    ringkasan = pd.DataFrame([
        ["Data awal (file CSV)", n_awal, n_kolom, f"{missing_awal_total} sel kosong pada {baris_missing_awal} baris"],
        ["Hapus duplikat", n_setelah_dup, n_kolom, f"{n_dup} baris duplikat dihapus"],
        ["Split Train / Validasi / Test", n_setelah_dup, n_kolom,
         f"{len(train_raw)} / {len(val_raw)} / {len(test_raw)} baris (stratified 70/15/15)"],
        ["Deteksi outlier IQR (data train asli)", n_setelah_dup, n_kolom,
         f"{n_out_cells_total} sel outlier pada {n_out_rows_total} baris (Train: {n_removed_train} baris / {n_removed_train/len(train_raw)*100:.2f}%)"],
        ["Skenario A — Outlier Dipertahankan", len(train_clean) + len(val_clean) + len(test_clean), n_kolom,
         f"Train={len(train_clean)} (0 baris dihapus), Val={len(val_clean)}, Test={len(test_clean)}; {n_imp} sel diimputasi median"],
        ["Skenario B — Outlier Dihapus di Train", len(train_drop_clean) + len(val_drop_clean) + len(test_drop_clean), n_kolom,
         f"Train={len(train_drop_clean)} ({n_removed_train} baris outlier dihapus), Val={len(val_drop_clean)} & Test={len(test_drop_clean)} tetap utuh"],
        ["Standardisasi (Z-score)", n_setelah_dup, n_kolom,
         "StandardScaler di-fit terpisah hanya pada data training masing-masing skenario"],
    ], columns=["tahap", "jumlah_baris", "jumlah_kolom", "keterangan"])
    ringkasan.to_csv(os.path.join(OUT_DIR, "ringkasan_preprocessing.csv"), index=False)

    rincian_rows = []
    for nama in ["Train", "Validasi", "Test"]:
        raw_s = splits_raw[nama]
        cln_s = splits_clean[nama]
        sub = log_df[log_df["split"] == nama]
        rincian_rows.append({
            "split": nama,
            "baris_awal": len(raw_s),
            "baris_skenario_A": len(cln_s),
            "baris_skenario_B": len(train_drop_clean) if nama == "Train" else len(cln_s),
            "baris_ber_outlier": outlier_rows_per_split[nama],
            "missing_sebelum": int(raw_s[features].isna().sum().sum()),
            "missing_sesudah": 0,
            "sel_diimputasi": int((sub["jenis_perubahan"] == "Imputasi (missing value)").sum()),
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
            "median_pengisi_A": round(float(medians_ret[c]), 4),
            "median_pengisi_B": round(float(medians_drop[c]), 4),
            "outlier_terdeteksi_total": outlier_cells_per_feat[c],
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

    # Grafik distribusi target & korelasi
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

    print(f"Skenario A (Outlier Dipertahankan): train={len(train_clean)}, val={len(val_clean)}, test={len(test_clean)}")
    print(f"Skenario B (Outlier Dihapus Train): train={len(train_drop_clean)} (dibuang {n_removed_train} baris: {removed_class_dist}), val={len(val_drop_clean)}, test={len(test_drop_clean)}")
    print(f"Semua output 2 skenario disimpan di: {OUT_DIR}")


if __name__ == "__main__":
    main()
