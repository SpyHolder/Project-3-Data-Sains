"""
Script Eksperimen & Pelatihan Backpropagation Neural Network (BPNN)
Dataset: Water Potability (output_preprocessing/)
Menjalankan 4 skenario eksperimen, mengevaluasi metrik klasifikasi biner,
memilih model terbaik, dan menyimpan artefak model + grafik untuk aplikasi web & laporan.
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


def save_plots(best_exp, all_exps, best_model):
    # 1. Training Curves (Loss & Accuracy)
    hist = best_model.history
    epochs_range = range(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs_range, hist["train_loss"], label="Train Loss", color="#0284c7", linewidth=2)
    axes[0].plot(epochs_range, hist["val_loss"], label="Val Loss", color="#f97316", linewidth=2)
    axes[0].axvline(best_model.best_epoch, color="#16a34a", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_model.best_epoch})")
    axes[0].set_title(f"Kurva Loss - {best_exp['name']}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, hist["train_acc"], label="Train Accuracy", color="#0284c7", linewidth=2)
    axes[1].plot(epochs_range, hist["val_acc"], label="Val Accuracy", color="#f97316", linewidth=2)
    axes[1].axvline(best_model.best_epoch, color="#16a34a", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_model.best_epoch})")
    axes[1].set_title(f"Kurva Akurasi - {best_exp['name']}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
    plt.close()

    # 2. Confusion Matrix (Test Set)
    cm = np.array(best_exp["test_metrics"]["confusion_matrix"]["matrix"])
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
    ax.set_title(f"Confusion Matrix (Test Set) - {best_exp['name']}")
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

    # 3. Experiment Comparison Bar Chart
    names = [e["name"] for e in all_exps]
    acc = [e["test_metrics"]["accuracy"] * 100 for e in all_exps]
    f1 = [e["test_metrics"]["f1_score"] * 100 for e in all_exps]
    auc = [e["test_metrics"]["roc_auc"] * 100 for e in all_exps]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - w, acc, w, label="Accuracy (%)", color="#0284c7")
    ax.bar(x, f1, w, label="F1-Score (%)", color="#10b981")
    ax.bar(x + w, auc, w, label="ROC-AUC (%)", color="#8b5cf6")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Skor (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Perbandingan Performa 4 Eksperimen Model BPNN (Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for idx in range(len(names)):
        ax.text(x[idx] - w, acc[idx] + 1.2, f"{acc[idx]:.1f}%", ha="center", fontsize=8)
        ax.text(x[idx], f1[idx] + 1.2, f"{f1[idx]:.1f}%", ha="center", fontsize=8)
        ax.text(x[idx] + w, auc[idx] + 1.2, f"{auc[idx]:.1f}%", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "experiment_comparison.png"), dpi=150)
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(PREP_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(PREP_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(PREP_DIR, "test.csv"))
    prep = joblib.load(os.path.join(PREP_DIR, "preprocessor.pkl"))

    features = prep["features"]
    target = "Potability"

    X_train, y_train = train_df[features].values, train_df[target].values
    X_val, y_val = val_df[features].values, val_df[target].values
    X_test, y_test = test_df[features].values, test_df[target].values

    experiments_config = [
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

    results = []
    trained_models = {}

    print("=" * 80)
    print("MENJALANKAN EKSPERIMEN BACKPROPAGATION NEURAL NETWORK (WATER POTABILITY)")
    print("=" * 80)

    for cfg in experiments_config:
        model = BackpropagationNN(input_dim=len(features), **cfg["params"])
        model.fit(X_train, y_train, X_val, y_val)

        val_prob = model.predict_proba(X_val)
        test_prob = model.predict_proba(X_test)

        val_metrics = evaluate_predictions(y_val, val_prob)
        test_metrics = evaluate_predictions(y_test, test_prob)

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

    # Pilih model terbaik berdasarkan skor gabungan Validation (0.5 * ROC-AUC + 0.5 * F1-Score)
    # agar seimbang antara diskriminasi probabilitas dan keseimbangan Precision-Recall
    best_exp = max(
        results,
        key=lambda r: 0.5 * r["val_metrics"]["roc_auc"] + 0.5 * r["val_metrics"]["f1_score"],
    )
    best_model = trained_models[best_exp["id"]]

    print("=" * 80)
    print(f"MODEL TERBAIK: {best_exp['name']}")
    print(f"Test Metrics : Acc={best_exp['test_metrics']['accuracy']:.4f}, "
          f"Prec={best_exp['test_metrics']['precision']:.4f}, "
          f"Rec={best_exp['test_metrics']['recall']:.4f}, "
          f"F1={best_exp['test_metrics']['f1_score']:.4f}, "
          f"AUC={best_exp['test_metrics']['roc_auc']:.4f}")
    print("=" * 80)

    # Simpan model terbaik
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_bpnn_model.pkl"))

    # Simpan grafik
    save_plots(best_exp, results, best_model)

    # Simpan ringkasan JSON untuk backend FastAPI & frontend visualisasi
    summary_payload = {
        "dataset": {
            "name": "Water Potability Dataset",
            "total_samples": int(len(train_df) + len(val_df) + len(test_df)),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "split_ratio": "70% Training / 15% Validation / 15% Testing",
            "features": features,
            "target": target,
            "class_distribution": {
                "train": {str(k): int(v) for k, v in train_df[target].value_counts().items()},
                "val": {str(k): int(v) for k, v in val_df[target].value_counts().items()},
                "test": {str(k): int(v) for k, v in test_df[target].value_counts().items()},
            },
        },
        "best_model_id": best_exp["id"],
        "selection_criterion": "Skor gabungan Validation (50% ROC-AUC + 50% F1-Score) untuk keseimbangan kelas",
        "experiments": results,
    }

    with open(os.path.join(OUTPUT_DIR, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Semua artefak berhasil disimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
