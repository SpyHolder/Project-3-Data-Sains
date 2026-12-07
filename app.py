"""
FastAPI Backend untuk Aplikasi Klasifikasi Kelayakan Air Minum (Water Potability)
menggunakan Backpropagation Neural Network (BPNN).
"""

import json
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREP_DIR = os.path.join(BASE_DIR, "output_preprocessing")
MODEL_DIR = os.path.join(BASE_DIR, "model_artifacts")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(
    title="AquaBPNN — Klasifikasi Kelayakan Air Minum",
    description="API Klasifikasi Biner Kualitas Air Minum menggunakan Backpropagation Neural Network",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount folder statis & aset visualisasi
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if os.path.exists(PREP_DIR):
    app.mount("/preprocessing-assets", StaticFiles(directory=PREP_DIR), name="preprocessing-assets")
if os.path.exists(MODEL_DIR):
    app.mount("/model-assets", StaticFiles(directory=MODEL_DIR), name="model-assets")

# Metadata & Referensi Open-Access 9 Fitur Kualitas Air (WHO IRIS & US EPA — Gratis Tanpa Login)
FEATURE_METADATA = {
    "ph": {
        "label": "pH Air",
        "unit": "pH (0–14)",
        "ideal_min": 6.5,
        "ideal_max": 8.5,
        "step": 0.01,
        "description": "Tingkat keasaman atau kebasaan air minum.",
        "reference": "WHO Guidelines for Drinking-water Quality (2022): rentang optimal pH 6,5–8,5.",
        "reference_url": "https://iris.who.int/handle/10665/352581",
    },
    "Hardness": {
        "label": "Kesadahan (Hardness)",
        "unit": "mg/L",
        "ideal_min": 60.0,
        "ideal_max": 200.0,
        "step": 0.1,
        "description": "Kandungan garam kalsium dan magnesium terlarut dalam air.",
        "reference": "WHO Guidelines for Drinking-water Quality (2022) & Patel et al. (2022).",
        "reference_url": "https://iris.who.int/handle/10665/352581",
    },
    "Solids": {
        "label": "Total Padatan Terlarut (TDS)",
        "unit": "ppm (mg/L)",
        "ideal_min": 0.0,
        "ideal_max": 1000.0,
        "step": 10.0,
        "description": "Total mineral organik dan anorganik terlarut dalam air.",
        "reference": "WHO Guidelines (2022): batas penerimaan TDS < 1000 mg/L (ideal < 500 mg/L).",
        "reference_url": "https://iris.who.int/handle/10665/352581",
    },
    "Chloramines": {
        "label": "Kloramin (Chloramines)",
        "unit": "ppm (mg/L)",
        "ideal_min": 0.0,
        "ideal_max": 4.0,
        "step": 0.01,
        "description": "Disinfektan utama pada sistem pengolahan air minum.",
        "reference": "US EPA National Primary Drinking Water Regulations: batas aman kloramin ≤ 4 mg/L.",
        "reference_url": "https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations",
    },
    "Sulfate": {
        "label": "Sulfat (Sulfate)",
        "unit": "mg/L",
        "ideal_min": 0.0,
        "ideal_max": 250.0,
        "step": 0.1,
        "description": "Senyawa sulfat alami dari mineral, tanah, dan batuan.",
        "reference": "WHO Guidelines (2022): konsentrasi > 250 mg/L memengaruhi rasa & kualitas air.",
        "reference_url": "https://iris.who.int/handle/10665/352581",
    },
    "Conductivity": {
        "label": "Konduktivitas (Conductivity)",
        "unit": "µS/cm",
        "ideal_min": 0.0,
        "ideal_max": 400.0,
        "step": 0.5,
        "description": "Kemampuan air menghantarkan arus listrik akibat konsentrasi ion.",
        "reference": "WHO Guidelines (2022) & MDPI Sustainability (2022): batas acuan ≤ 400 µS/cm.",
        "reference_url": "https://doi.org/10.3390/su141811467",
    },
    "Organic_carbon": {
        "label": "Karbon Organik Total (TOC)",
        "unit": "ppm (mg/L)",
        "ideal_min": 0.0,
        "ideal_max": 4.0,
        "step": 0.05,
        "description": "Jumlah karbon dalam senyawa organik alami maupun sintetis.",
        "reference": "US EPA Drinking Water Regulations: TOC air olahan ideal < 2–4 mg/L.",
        "reference_url": "https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations",
    },
    "Trihalomethanes": {
        "label": "Trihalometana (THM)",
        "unit": "µg/L (ppm)",
        "ideal_min": 0.0,
        "ideal_max": 80.0,
        "step": 0.1,
        "description": "Senyawa sampingan hasil reaksi klorin dengan bahan organik.",
        "reference": "US EPA NPDWR & WHO Guidelines (2022): batas aman total THM ≤ 80 µg/L.",
        "reference_url": "https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations",
    },
    "Turbidity": {
        "label": "Kekeruhan (Turbidity)",
        "unit": "NTU",
        "ideal_min": 0.0,
        "ideal_max": 5.0,
        "step": 0.01,
        "description": "Ukuran hamburan cahaya akibat partikel tersuspensi dalam air.",
        "reference": "WHO Guidelines (2022) & US EPA: batas kekeruhan air minum ≤ 5 NTU.",
        "reference_url": "https://iris.who.int/handle/10665/352581",
    },
}

# Daftar Jurnal & Dokumen Referensi Open Access (Gratis, Publik, Tanpa Login Institusi)
OPEN_ACCESS_REFERENCES = [
    {
        "category": "Dataset Publik",
        "title": "Water Quality (Water Potability Dataset — 3.276 Sampel, 9 Fitur)",
        "authors": "Aditya Kadiwal (2021) — Kaggle",
        "summary": "Sumber dataset publik yang digunakan dalam klasifikasi biner kelayakan air minum.",
        "url": "https://www.kaggle.com/datasets/adityakadiwal/water-potability",
    },
    {
        "category": "Teori Backpropagation (PDF Gratis)",
        "title": "Learning representations by back-propagating errors",
        "authors": "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986) — Nature 323, 533–536",
        "summary": "Paper fundamental penemu algoritma Backpropagation Neural Network (PDF terbuka dari Univ. of Toronto).",
        "url": "https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf",
    },
    {
        "category": "Jurnal Open Access (MDPI)",
        "title": "Evaluation of Machine Learning Algorithm on Drinking Water Quality for Better Sustainability",
        "authors": "MDPI Sustainability, Vol. 14, No. 18, 11467 (2022)",
        "summary": "Menguji model Machine Learning pada dataset Water Potability (3.276 data, 9 parameter) — bebas akses HTML & PDF.",
        "url": "https://doi.org/10.3390/su141811467",
    },
    {
        "category": "Jurnal Open Access (PMC / Hindawi)",
        "title": "A Machine Learning-Based Water Potability Prediction Model by Using Synthetic Minority Oversampling Technique and Explainable AI",
        "authors": "Patel, J., Amipara, C., Ahanger, T. A., et al. (2022) — Computational Intelligence and Neuroscience",
        "summary": "Klasifikasi kelayakan air minum (dataset Kaggle 3.276 data) dengan penanganan class imbalance dan Explainable AI.",
        "url": "https://doi.org/10.1155/2022/9283293",
    },
    {
        "category": "Jurnal Open Access (MDPI)",
        "title": "Comparative Analysis of Machine Learning and Deep Learning Models for Groundwater Potability Classification",
        "authors": "Suleiman, A. A., Yousafzai, A. K., & Zubair, M. (2023) — MDPI Engineering Proceedings 56(1), 249",
        "summary": "Perbandingan algoritma Machine Learning dan Neural Network/Deep Learning untuk klasifikasi kelayakan air.",
        "url": "https://www.mdpi.com/2673-4592/56/1/249",
    },
    {
        "category": "Standar Internasional (PDF Gratis)",
        "title": "Guidelines for Drinking-water Quality: 4th Edition Incorporating the 1st & 2nd Addenda",
        "authors": "World Health Organization — WHO IRIS (2022)",
        "summary": "Acuan baku mutu internasional untuk fitur pH, Hardness, Solids/TDS, Sulfate, Conductivity, Trihalomethanes, dan Turbidity.",
        "url": "https://iris.who.int/handle/10665/352581",
    },
    {
        "category": "Regulasi Publik (US EPA)",
        "title": "National Primary Drinking Water Regulations (NPDWR)",
        "authors": "U.S. Environmental Protection Agency (US EPA)",
        "summary": "Standar resmi batas aman Chloramines, Trihalomethanes (TTHMs), Organic Carbon (TOC), dan Turbidity.",
        "url": "https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations",
    },
]

# Load preprocessor, model terbaik untuk 2 skenario (retained & dropped), dan hasil eksperimen
preprocessors = {
    "retained": joblib.load(os.path.join(PREP_DIR, "preprocessor.pkl")),
    "dropped": joblib.load(os.path.join(PREP_DIR, "preprocessor_drop.pkl")),
}
bpnn_models = {
    "retained": joblib.load(os.path.join(MODEL_DIR, "best_bpnn_retained.pkl")),
    "dropped": joblib.load(os.path.join(MODEL_DIR, "best_bpnn_dropped.pkl")),
}
preprocessor = preprocessors["retained"]
bpnn_model = bpnn_models["retained"]
with open(os.path.join(MODEL_DIR, "experiment_results.json"), "r", encoding="utf-8") as f:
    experiment_results = json.load(f)


class WaterInput(BaseModel):
    ph: Optional[float] = Field(default=None, description="pH air (0-14)")
    Hardness: Optional[float] = Field(default=None, description="Kesadahan (mg/L)")
    Solids: Optional[float] = Field(default=None, description="Total Dissolved Solids (ppm)")
    Chloramines: Optional[float] = Field(default=None, description="Kloramin (ppm)")
    Sulfate: Optional[float] = Field(default=None, description="Sulfat (mg/L)")
    Conductivity: Optional[float] = Field(default=None, description="Konduktivitas (µS/cm)")
    Organic_carbon: Optional[float] = Field(default=None, description="Karbon Organik (ppm)")
    Trihalomethanes: Optional[float] = Field(default=None, description="Trihalometana (µg/L)")
    Turbidity: Optional[float] = Field(default=None, description="Kekeruhan (NTU)")
    scenario: str = Field(default="retained", description="Skenario model: 'retained' (Skenario A) atau 'dropped' (Skenario B)")


def preprocess_single(raw_dict: dict, scenario: str = "retained") -> tuple[np.ndarray, dict, list[str], list[str]]:
    """
    Menerapkan pipeline preprocessing sesuai skenario terpilih:
    1. Imputasi missing value menggunakan median training skenario tersebut
    2. Deteksi outlier informatif terhadap batas whisker training (nilai input tidak dipotong)
    3. Standardisasi menggunakan StandardScaler skenario tersebut
    """
    prep_obj = preprocessors.get(scenario, preprocessors["retained"])
    features = prep_obj["features"]
    medians = prep_obj["medians"]
    lower = prep_obj["lower"]
    upper = prep_obj["upper"]
    scaler = prep_obj["scaler"]

    imputed_fields = []
    outlier_fields = []
    cleaned = {}

    for feat in features:
        val = raw_dict.get(feat)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            val = float(medians[feat])
            imputed_fields.append(feat)
        else:
            val = float(val)

        lo = float(lower[feat])
        hi = float(upper[feat])
        if val < lo or val > hi:
            outlier_fields.append(feat)
        cleaned[feat] = val

    df_in = pd.DataFrame([cleaned], columns=features)
    X_scaled = scaler.transform(df_in)
    return X_scaled, cleaned, imputed_fields, outlier_fields


def compute_local_sensitivity(X_scaled: np.ndarray, features: list[str], model) -> list[dict]:
    """Menghitung sensitivitas lokal (gradien numerik dP/dx) untuk interpretabilitas BPNN."""
    eps = 1e-3
    impacts = []
    for idx, feat in enumerate(features):
        X_plus = X_scaled.copy()
        X_minus = X_scaled.copy()
        X_plus[0, idx] += eps
        X_minus[0, idx] -= eps
        p_plus = float(model.predict_proba(X_plus)[0])
        p_minus = float(model.predict_proba(X_minus)[0])
        grad = (p_plus - p_minus) / (2.0 * eps)
        contrib = grad * float(X_scaled[0, idx])
        impacts.append({
            "feature": feat,
            "label": FEATURE_METADATA[feat]["label"],
            "z_score": round(float(X_scaled[0, idx]), 3),
            "gradient": round(grad, 4),
            "contribution": round(contrib, 4),
        })
    impacts.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return impacts


@app.get("/")
def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html belum tersedia.")
    return FileResponse(index_path)


@app.get("/api/model-info")
def get_model_info():
    features_info = []
    for feat in preprocessor["features"]:
        meta = FEATURE_METADATA[feat].copy()
        meta["name"] = feat
        meta["median"] = round(float(preprocessor["medians"][feat]), 2)
        meta["iqr_lower"] = round(float(preprocessor["lower"][feat]), 2)
        meta["iqr_upper"] = round(float(preprocessor["upper"][feat]), 2)
        features_info.append(meta)

    missing_df = pd.read_csv(os.path.join(PREP_DIR, "missing_value_sebelum.csv"), index_col=0)
    outlier_df = pd.read_csv(os.path.join(PREP_DIR, "outlier_report.csv"), index_col=0)
    outlier_df.index.name = "feature"
    missing_df.index.name = "feature"

    return {
        "model_summary": experiment_results,
        "features": features_info,
        "open_access_references": OPEN_ACCESS_REFERENCES,
        "preprocessing_report": {
            "missing_values": missing_df.reset_index().to_dict(orient="records"),
            "outliers": outlier_df.round(4).reset_index().to_dict(orient="records"),
        },
    }


@app.get("/api/samples")
def get_demo_samples():
    """Mengambil 4 sampel nyata dari test.csv (di-inverse transform ke skala asli) untuk demo cepat."""
    test_df = pd.read_csv(os.path.join(PREP_DIR, "test.csv"))
    features = preprocessor["features"]
    scaler = preprocessor["scaler"]

    X_test = test_df[features].values
    y_test = test_df["Potability"].values
    probs = bpnn_model.predict_proba(X_test)
    X_orig = scaler.inverse_transform(X_test)

    # Pilih 2 sampel Layak Minum (y=1, prob tinggi) dan 2 sampel Tidak Layak (y=0, prob rendah)
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]

    top_pos = pos_idx[np.argsort(-probs[pos_idx])[:2]]
    top_neg = neg_idx[np.argsort(probs[neg_idx])[:2]]

    samples = []
    for i, idx in enumerate(top_pos, start=1):
        samples.append({
            "name": f"Sampel Layak Minum #{i}",
            "actual_label": 1,
            "values": {f: round(float(X_orig[idx, j]), 2) for j, f in enumerate(features)},
        })
    for i, idx in enumerate(top_neg, start=1):
        samples.append({
            "name": f"Sampel Tidak Layak #{i}",
            "actual_label": 0,
            "values": {f: round(float(X_orig[idx, j]), 2) for j, f in enumerate(features)},
        })
    return {"samples": samples}


@app.post("/api/predict")
def predict_potability(payload: WaterInput):
    raw_dict = payload.model_dump()
    scenario = raw_dict.pop("scenario", "retained")
    if scenario not in bpnn_models:
        raise HTTPException(status_code=400, detail="Skenario tidak valid. Pilih 'retained' atau 'dropped'.")

    model = bpnn_models[scenario]
    features = preprocessors[scenario]["features"]

    X_scaled, cleaned, imputed_fields, outlier_fields = preprocess_single(raw_dict, scenario)
    prob_potable = float(model.predict_proba(X_scaled)[0])
    prob_not_potable = 1.0 - prob_potable
    threshold = float(model.threshold)
    prediction = int(prob_potable >= threshold)

    # Hitung juga prediksi dari skenario pembanding untuk ditampilkan berdampingan
    other_key = "dropped" if scenario == "retained" else "retained"
    X_other, _, _, _ = preprocess_single(raw_dict, other_key)
    other_model = bpnn_models[other_key]
    other_prob = float(other_model.predict_proba(X_other)[0])
    other_pred = int(other_prob >= float(other_model.threshold))
    other_meta = experiment_results["scenarios"][other_key]
    active_meta = experiment_results["scenarios"][scenario]

    # Evaluasi masing-masing parameter terhadap rentang acuan WHO/Permenkes
    parameter_checks = []
    for feat in features:
        meta = FEATURE_METADATA[feat]
        val = cleaned[feat]
        in_range = meta["ideal_min"] <= val <= meta["ideal_max"]
        parameter_checks.append({
            "feature": feat,
            "label": meta["label"],
            "value": round(val, 2),
            "unit": meta["unit"],
            "ideal_range": f"{meta['ideal_min']} – {meta['ideal_max']}",
            "status": "Normal" if in_range else "Di Luar Rentang Ideal",
            "in_range": in_range,
        })

    sensitivity = compute_local_sensitivity(X_scaled, features, model)

    confidence = prob_potable if prediction == 1 else prob_not_potable
    if confidence >= 0.75:
        confidence_level = "Tinggi"
    elif confidence >= 0.60:
        confidence_level = "Sedang"
    else:
        confidence_level = "Rendah (Mendekati Batas Keputusan)"

    return {
        "scenario": scenario,
        "scenario_label": active_meta["label"],
        "prediction": prediction,
        "label": "Layak Minum (Potable)" if prediction == 1 else "Tidak Layak Minum (Not Potable)",
        "probability_potable": round(prob_potable, 4),
        "probability_not_potable": round(prob_not_potable, 4),
        "confidence": round(confidence, 4),
        "confidence_level": confidence_level,
        "threshold": threshold,
        "imputed_fields": imputed_fields,
        "outlier_fields": outlier_fields,
        "clipped_fields": [],
        "comparison": {
            "scenario": other_key,
            "scenario_label": other_meta["label"],
            "prediction": other_pred,
            "label": "Layak Minum (Potable)" if other_pred == 1 else "Tidak Layak Minum (Not Potable)",
            "probability_potable": round(other_prob, 4),
            "agrees": other_pred == prediction,
        },
        "parameter_checks": parameter_checks,
        "feature_sensitivity": sensitivity,
    }
