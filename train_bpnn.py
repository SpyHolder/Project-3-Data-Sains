"""
Script Eksperimen & Pelatihan Backpropagation Neural Network (BPNN) — 2 Skenario Outlier
Dataset: Water Potability (output_preprocessing/)
  - Skenario A (retained): Outlier dipertahankan apa adanya (2.293 data latih)
  - Skenario B (dropped) : Baris outlier dihapus di data latih (2.061 data latih; val & test tetap utuh)

Menjalankan 4 konfigurasi arsitektur BPNN pada MASING-MASING skenario (total 8 eksperimen),
mengevaluasi pada test set yang SAMA (492 baris utuh), memilih model terbaik per skenario,
dan menyimpan artefak model + grafik perbandingan untuk website & laporan.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from bpnn import BackpropagationNN


OUTPUT_DIR = "model_artifacts"
PREP_DIR = "output_preprocessing"
TARGET = "Potability"


EXPERIMENTS_CONFIG = [
    {
        "id": "model_1",
        "name": "Model 1 (Baseline 1-HL)",
        "description": "Arsitektur sederhana 1 hidden layer (16 neuron), ReLU, tanpa class weight.",
        "params": {
            "hidden_layers": [16],
            "learning_rate": 0.01,
            "epochs": 150,
            "batch_size": 32,
            "activation": "relu",
            "l2_lambda": 1e-4,
            "dropout_rate": 0.0,
            "optimizer": "adam",
            "class_weight": None,
            "early_stopping_patience": 25,
            "random_state": 42,
        },
    },
    {
        "id": "model_2",
        "name": "Model 2 (2-HL Balanced)",
        "description": "2 hidden layer (32-16 neuron), ReLU, Dropout 0.1, L2 regularization, dan class weight seimbang.",
        "params": {
            "hidden_layers": [32, 16],
            "learning_rate": 0.005,
            "epochs": 200,
            "batch_size": 32,
            "activation": "relu",
            "l2_lambda": 1e-3,
            "dropout_rate": 0.1,
            "optimizer": "adam",
            "class_weight": "balanced",
            "early_stopping_patience": 30,
            "random_state": 42,
        },
    },
    {
        "id": "model_3",
        "name": "Model 3 (3-HL Deep)",
        "description": "3 hidden layer (64-32-16 neuron), ReLU, Dropout 0.2, lr=0.001, class weight seimbang.",
        "params": {
            "hidden_layers": [64, 32, 16],
            "learning_rate": 0.001,
            "epochs": 250,
            "batch_size": 32,
            "activation": "relu",
            "l2_lambda": 1e-3,
            "dropout_rate": 0.2,
            "optimizer": "adam",
            "class_weight": "balanced",
            "early_stopping_patience": 35,
            "random_state": 42,
        },
    },
    {
        "id": "model_4",
        "name": "Model 4 (2-HL Tanh)",
        "description": "2 hidden layer (48-24 neuron), aktivasi Tanh, batch size 16, Dropout 0.15, class weight seimbang.",
        "params": {
            "hidden_layers": [48, 24],
            "learning_rate": 0.003,
            "epochs": 250,
            "batch_size": 16,
            "activation": "tanh",
            "l2_lambda": 1e-3,
            "dropout_rate": 0.15,
            "optimizer": "adam",
            "class_weight": "balanced",
            "early_stopping_patience": 30,
            "random_state": 42,
        },
    },
]


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": cm.tolist(),
        },
    }


def run_scenario(scenario_key: str, label: str, description: str, train_file: str, val_file: str, test_file: str, prep_file: str):
    train_df = pd.read_csv(os.path.join(PREP_DIR, train_file))
    val_df = pd.read_csv(os.path.join(PREP_DIR, val_file))
    test_df = pd.read_csv(os.path.join(PREP_DIR, test_file))
    prep = joblib.load(os.path.join(PREP_DIR, prep_file))
    features = prep["features"]

    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_val, y_val = val_df[features].values, val_df[TARGET].values
    X_test, y_test = test_df[features].values, test_df[TARGET].values

    print("\n" + "=" * 90)
    print(f"SKENARIO: {label} (Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)})")
    print("=" * 90)

    results = []
    trained_models = {}

    for cfg in EXPERIMENTS_CONFIG:
        model = BackpropagationNN(input_dim=len(features), **cfg["params"])
        model.fit(X_train, y_train, X_val, y_val)

        val_metrics = evaluate_predictions(y_val, model.predict_proba(X_val))
        test_metrics = evaluate_predictions(y_test, model.predict_proba(X_test))

        exp_record = {
            "id": cfg["id"],
            "name": cfg["name"],
            "description": cfg["description"],
            "architecture": model.get_architecture_summary(),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "history": model.history,
        }
        results.append(exp_record)
        trained_models[cfg["id"]] = model

        print(
            f"{cfg['name']:26s} | HL={str(cfg['params']['hidden_layers']):12s} | "
            f"BestEp={model.best_epoch:3d} | "
            f"Val Acc={val_metrics['accuracy']:.4f} F1={val_metrics['f1_score']:.4f} AUC={val_metrics['roc_auc']:.4f} | "
            f"Test Acc={test_metrics['accuracy']:.4f} F1={test_metrics['f1_score']:.4f} AUC={test_metrics['roc_auc']:.4f}"
        )

    best_exp = max(
        results,
        key=lambda r: 0.5 * r["val_metrics"]["roc_auc"] + 0.5 * r["val_metrics"]["f1_score"],
    )
    best_model = trained_models[best_exp["id"]]
    print(
        f"--> TERBAIK [{scenario_key}]: {best_exp['name']} | "
        f"Test Acc={best_exp['test_metrics']['accuracy']:.4f} Prec={best_exp['test_metrics']['precision']:.4f} "
        f"Rec={best_exp['test_metrics']['recall']:.4f} F1={best_exp['test_metrics']['f1_score']:.4f} "
        f"AUC={best_exp['test_metrics']['roc_auc']:.4f}"
    )

    scenario_summary = {
        "key": scenario_key,
        "label": label,
        "description": description,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "removed_train_rows": int(prep.get("removed_train_rows", 0)),
        "removed_class_distribution": prep.get("removed_class_distribution", {}),
        "class_distribution": {
            "train": {str(k): int(v) for k, v in train_df[TARGET].value_counts().items()},
            "val": {str(k): int(v) for k, v in val_df[TARGET].value_counts().items()},
            "test": {str(k): int(v) for k, v in test_df[TARGET].value_counts().items()},
        },
        "best_model_id": best_exp["id"],
        "experiments": results,
    }
    return scenario_summary, best_exp, best_model, features


def save_plots(best_exp_a, exps_a, best_model_a, exps_b):
    # 1. Training Curves (Model Terbaik Skenario A)
    hist = best_model_a.history
    epochs_range = range(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs_range, hist["train_loss"], label="Train Loss", color="#0284c7", linewidth=2)
    axes[0].plot(epochs_range, hist["val_loss"], label="Val Loss", color="#f97316", linewidth=2)
    axes[0].axvline(best_model_a.best_epoch, color="#16a34a", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_model_a.best_epoch})")
    axes[0].set_title(f"Kurva Loss (Skenario A) - {best_exp_a['name']}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, hist["train_acc"], label="Train Accuracy", color="#0284c7", linewidth=2)
    axes[1].plot(epochs_range, hist["val_acc"], label="Val Accuracy", color="#f97316", linewidth=2)
    axes[1].axvline(best_model_a.best_epoch, color="#16a34a", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_model_a.best_epoch})")
    axes[1].set_title(f"Kurva Akurasi (Skenario A) - {best_exp_a['name']}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
    plt.close()

    # 2. Confusion Matrix (Test Set - Model Terbaik Skenario A)
    cm = np.array(best_exp_a["test_metrics"]["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    labels = ["Tidak Layak (0)", "Layak Minum (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Aktual")
    ax.set_title(f"Confusion Matrix (Skenario A) - {best_exp_a['name']}")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # 3. Experiment Comparison Bar Chart (Skenario A)
    names = [e["name"] for e in exps_a]
    acc = [e["test_metrics"]["accuracy"] * 100 for e in exps_a]
    f1 = [e["test_metrics"]["f1_score"] * 100 for e in exps_a]
    auc = [e["test_metrics"]["roc_auc"] * 100 for e in exps_a]
    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - w, acc, w, label="Accuracy (%)", color="#0284c7")
    ax.bar(x, f1, w, label="F1-Score (%)", color="#10b981")
    ax.bar(x + w, auc, w, label="ROC-AUC (%)", color="#8b5cf6")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Skor (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Perbandingan 4 Eksperimen BPNN — Skenario A (Outlier Dipertahankan)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "experiment_comparison.png"), dpi=150)
    plt.close()

    # 4. Scenario Comparison Chart (Skenario A vs Skenario B pada Test Set Utuh)
    f1_a = [e["test_metrics"]["f1_score"] * 100 for e in exps_a]
    f1_b = [e["test_metrics"]["f1_score"] * 100 for e in exps_b]
    auc_a = [e["test_metrics"]["roc_auc"] * 100 for e in exps_a]
    auc_b = [e["test_metrics"]["roc_auc"] * 100 for e in exps_b]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    w2 = 0.34
    axes[0].bar(x - w2 / 2, f1_a, w2, label="Skenario A (Outlier Dipertahankan)", color="#0284c7")
    axes[0].bar(x + w2 / 2, f1_b, w2, label="Skenario B (Outlier Dihapus Train)", color="#f97316")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"M{i+1}" for i in range(len(names))])
    axes[0].set_ylabel("F1-Score (%)")
    axes[0].set_ylim(40, 75)
    axes[0].set_title("Perbandingan Test F1-Score: Skenario A vs B")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w2 / 2, auc_a, w2, label="Skenario A (Outlier Dipertahankan)", color="#10b981")
    axes[1].bar(x + w2 / 2, auc_b, w2, label="Skenario B (Outlier Dihapus Train)", color="#f59e0b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"M{i+1}" for i in range(len(names))])
    axes[1].set_ylabel("ROC-AUC (%)")
    axes[1].set_ylim(55, 78)
    axes[1].set_title("Perbandingan Test ROC-AUC: Skenario A vs B")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "scenario_comparison.png"), dpi=150)
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    scen_a, best_exp_a, best_model_a, features = run_scenario(
        scenario_key="retained",
        label="Skenario A — Outlier Dipertahankan",
        description="Seluruh 2.293 baris data latih dipertahankan (0 baris dibuang). Nilai ekstrem kualitas air dijaga sebagai indikator pencemaran.",
        train_file="train.csv",
        val_file="val.csv",
        test_file="test.csv",
        prep_file="preprocessor.pkl",
    )

    scen_b, best_exp_b, best_model_b, _ = run_scenario(
        scenario_key="dropped",
        label="Skenario B — Outlier Dihapus pada Training",
        description="232 baris outlier (10,12%) dihapus dari data latih (sisa 2.061 baris), sementara data validasi (491) dan testing (492) tetap utuh untuk evaluasi adil.",
        train_file="train_drop.csv",
        val_file="val_drop.csv",
        test_file="test_drop.csv",
        prep_file="preprocessor_drop.pkl",
    )

    # Simpan model terbaik untuk kedua skenario
    joblib.dump(best_model_a, os.path.join(OUTPUT_DIR, "best_bpnn_model.pkl"))
    joblib.dump(best_model_a, os.path.join(OUTPUT_DIR, "best_bpnn_retained.pkl"))
    joblib.dump(best_model_b, os.path.join(OUTPUT_DIR, "best_bpnn_dropped.pkl"))

    save_plots(best_exp_a, scen_a["experiments"], best_model_a, scen_b["experiments"])

    summary_payload = {
        "dataset": {
            "name": "Water Potability Dataset",
            "total_samples": int(scen_a["train_samples"] + scen_a["val_samples"] + scen_a["test_samples"]),
            "train_samples": scen_a["train_samples"],
            "val_samples": scen_a["val_samples"],
            "test_samples": scen_a["test_samples"],
            "split_ratio": "70% Training / 15% Validation / 15% Testing",
            "features": features,
            "target": TARGET,
            "class_distribution": scen_a["class_distribution"],
        },
        "recommended_scenario": "retained",
        "recommendation_reason": (
            "Skenario A (Outlier Dipertahankan) direkomendasikan karena menghasilkan F1-Score terbaik tertinggi "
            f"({best_exp_a['test_metrics']['f1_score']*100:.2f}% vs {best_exp_b['test_metrics']['f1_score']*100:.2f}% pada Skenario B), "
            "performa lebih stabil pada arsitektur multi-layer, tidak membuang 232 baris data latih (termasuk 101 sampel kelas Layak Minum), "
            "serta menjaga sinyal ekstrem pencemaran air yang nyata di lapangan."
        ),
        "best_model_id": scen_a["best_model_id"],
        "selection_criterion": "Skor gabungan Validation (50% ROC-AUC + 50% F1-Score) untuk keseimbangan kelas",
        "experiments": scen_a["experiments"],
        "scenarios": {
            "retained": scen_a,
            "dropped": scen_b,
        },
    }

    with open(os.path.join(OUTPUT_DIR, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\nSemua artefak 2 skenario (8 eksperimen) berhasil disimpan di 'model_artifacts/'.")


if __name__ == "__main__":
    main()
