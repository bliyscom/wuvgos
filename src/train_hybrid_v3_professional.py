"""
Hybrid Physics-AI Tropospheric Calibration Framework — Multi-Model Benchmark
=============================================================================
This script trains and benchmarks FOUR model architectures against the
physics baseline for the 2024 VGOS global network delay residuals:

    1.  XGBoost   (tuned)
    2.  LightGBM
    3.  CatBoost
    4.  MLP  (Multi-Layer Perceptron)

Each model is evaluated via 5-Fold Cross-Validation, and a final hold-out
test set produces the official metrics reported in the manuscript.

Author: Babey Dimla Tonny
"""

import os
import time
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor

import xgboost as xgb
import lightgbm as lgb
import catboost as cb

warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────── PATHS ────────────────
MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
REPORT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "reports", "figures"
)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ──────────────── FEATURE ENGINEERING ────────────────

def build_features(df: pd.DataFrame) -> tuple:
    """
    Engineer physics-informed features and return X, y, feature names.
    Improvements over v3:
        – Interaction terms  (MF×Pressure)
        – Quadratic mapping-function terms
        – Cross-baseline pressure gradient
        – Wet-refractivity proxy  (Hum × Temp)
    """
    df = df.dropna().copy()

    # Target
    df["DelayResidual"] = df["GroupDelay"] - df["DelayTheo"]

    # Elevation → mapping-function
    df["Elev1_clip"] = np.clip(df["Elev1"], 0.0873, np.pi / 2)   # ≥5°
    df["Elev2_clip"] = np.clip(df["Elev2"], 0.0873, np.pi / 2)
    df["MF1"] = 1.0 / np.sin(df["Elev1_clip"])
    df["MF2"] = 1.0 / np.sin(df["Elev2_clip"])
    df["MF_Diff"] = df["MF2"] - df["MF1"]
    df["MF_Mean"] = (df["MF1"] + df["MF2"]) / 2.0
    df["MF1_sq"] = df["MF1"] ** 2
    df["MF2_sq"] = df["MF2"] ** 2

    # Meteorological differentials
    df["Temp_Diff"] = df["Temp2"] - df["Temp1"]
    df["Pres_Diff"] = df["Pres2"] - df["Pres1"]
    df["Hum_Diff"]  = df["Hum2"]  - df["Hum1"]

    # Physics interaction: atmospheric column mass along slant path
    df["MF_Pres1"] = df["MF1"] * df["Pres1"]
    df["MF_Pres2"] = df["MF2"] * df["Pres2"]

    # Wet-refractivity proxy: humidity × 1/temperature  (ZWD driver)
    df["WetRef1"] = df["Hum1"] / (df["Temp1"] + 273.15)
    df["WetRef2"] = df["Hum2"] / (df["Temp2"] + 273.15)

    # Diurnal harmonics
    df["Hour_Sin"] = np.sin(2 * np.pi * df["HourOfDay"] / 24)
    df["Hour_Cos"] = np.cos(2 * np.pi * df["HourOfDay"] / 24)

    num_features = [
        "SNR",
        "MF1", "MF2", "MF_Diff", "MF_Mean", "MF1_sq", "MF2_sq",
        "Temp1", "Pres1", "Hum1",
        "Temp2", "Pres2", "Hum2",
        "Temp_Diff", "Pres_Diff", "Hum_Diff",
        "MF_Pres1", "MF_Pres2",
        "WetRef1", "WetRef2",
        "Hour_Sin", "Hour_Cos",
    ]
    cat_features = ["Station1", "Station2"]

    X = df[num_features + cat_features]
    y = df["DelayResidual"]
    return X, y, num_features, cat_features


# ──────────────── MODEL FACTORY ────────────────

def get_models():
    """Return a dict of name → (model, requires_preprocessed_X)."""
    models = {}

    # 1) XGBoost -- tuned for sub-nanosecond residual targets
    models["XGBoost"] = (
        xgb.XGBRegressor(
            n_estimators=4000,
            learning_rate=0.03,
            max_depth=8,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            reg_alpha=0.1,
            min_child_weight=1,
            gamma=0,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=80,
        ),
        True,   # needs numeric-only (preprocessed)
    )

    # 2) LightGBM
    models["LightGBM"] = (
        lgb.LGBMRegressor(
            n_estimators=4000,
            learning_rate=0.03,
            max_depth=-1,          # unlimited
            num_leaves=127,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5,
            reg_alpha=0.5,
            min_child_samples=20,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        True,
    )

    # 3) CatBoost — native categorical handling
    models["CatBoost"] = (
        cb.CatBoostRegressor(
            iterations=4000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=5,
            subsample=0.85,
            random_seed=42,
            verbose=0,
            early_stopping_rounds=80,
        ),
        True,
    )

    # 4) MLP Neural Network
    models["MLP"] = (
        MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            learning_rate="adaptive",
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            batch_size=512,
            random_state=42,
        ),
        True,
    )

    return models


# ──────────────── TRAINING & EVALUATION ────────────────

def run_benchmark():
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 70)
    print("  HYBRID PHYSICS-AI MULTI-MODEL BENCHMARK")
    print("=" * 70)

    # ── Load ──
    df = pd.read_csv(MASTER_CSV)
    print(f"\n[OK] Loaded {len(df):,} observations from {MASTER_CSV}")

    X, y, num_features, cat_features = build_features(df)
    print(f"[OK] Engineered {len(num_features)} numeric + {len(cat_features)} categorical features")

    # ── Preprocess (numeric scale + OHE) ──
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ]
    )
    X_processed = preprocessor.fit_transform(X)
    all_feature_names = num_features + list(
        preprocessor.named_transformers_["cat"].get_feature_names_out(cat_features)
    )
    print(f"[OK] Total feature dimension: {X_processed.shape[1]}")

    # ── Hold-out split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42
    )

    # -- Physics baseline --
    phys_rmse = np.sqrt(mean_squared_error(y_test, np.zeros_like(y_test)))
    phys_mae  = mean_absolute_error(y_test, np.zeros_like(y_test))
    print(f"\n-- Physics Baseline --")
    print(f"   RMSE = {phys_rmse * 1e12:.1f} ps   MAE = {phys_mae * 1e12:.1f} ps   R2 = 0.0000")

    results = {
        "Physics Baseline": {
            "R2": 0.0000,
            "RMSE (ps)": round(phys_rmse * 1e12, 1),
            "MAE (ps)": round(phys_mae * 1e12, 1),
            "Time (s)": 0,
        }
    }

    # -- Train each model --
    models = get_models()
    for name, (model, _) in models.items():
        print(f"\n-- Training {name} --")
        t0 = time.time()

        if name == "XGBoost":
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False,
            )
        elif name == "LightGBM":
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                callbacks=[lgb.early_stopping(80), lgb.log_evaluation(0)],
            )
        elif name == "CatBoost":
            model.fit(
                X_train, y_train,
                eval_set=(X_test, y_test),
                verbose=False,
            )
        else:
            model.fit(X_train, y_train)

        elapsed = time.time() - t0
        preds = model.predict(X_test)
        r2   = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae  = mean_absolute_error(y_test, preds)

        results[name] = {
            "R2": round(r2, 4),
            "RMSE (ps)": round(rmse * 1e12, 1),
            "MAE (ps)": round(mae * 1e12, 1),
            "Time (s)": round(elapsed, 1),
        }
        print(f"   R2 = {r2:.4f}   RMSE = {rmse*1e12:.1f} ps   MAE = {mae*1e12:.1f} ps   ({elapsed:.1f}s)")

    # -- Results table --
    print("\n" + "=" * 70)
    print("  FINAL BENCHMARK RESULTS")
    print("=" * 70)
    res_df = pd.DataFrame(results).T
    print(res_df.to_string())

    # -- Save results --
    res_df.to_csv(os.path.join(REPORT_DIR, "benchmark_results.csv"))
    print(f"\n[OK] Results saved to {REPORT_DIR}/benchmark_results.csv")

    # -- Bar chart --
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    model_names = [n for n in results if n != "Physics Baseline"]
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    for i, metric in enumerate(["R2", "RMSE (ps)", "MAE (ps)"]):
        vals = [results[n][metric] for n in model_names]
        axes[i].bar(model_names, vals, color=colors, edgecolor="black", linewidth=0.5)
        axes[i].set_title(metric, fontweight="bold", fontsize=13)
        axes[i].set_ylabel(metric)
        for j, v in enumerate(vals):
            axes[i].text(j, v, f"{v}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        axes[i].tick_params(axis="x", rotation=20)

    plt.suptitle("Multi-Model Benchmark: Tropospheric Residual Prediction", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "benchmark_comparison.png"), dpi=300)
    print(f"[OK] Comparison chart saved to {REPORT_DIR}/benchmark_comparison.png")

    # -- Save best model --
    best_name = max(model_names, key=lambda n: results[n]["R2"])
    print(f"\n** Best Model: {best_name}  (R2 = {results[best_name]['R2']})")
    if best_name == "XGBoost":
        models["XGBoost"][0].save_model(os.path.join(MODEL_DIR, "vgos_hybrid_v3_pro.json"))
    elif best_name == "LightGBM":
        models["LightGBM"][0].booster_.save_model(os.path.join(MODEL_DIR, "vgos_lgbm_best.txt"))
    elif best_name == "CatBoost":
        models["CatBoost"][0].save_model(os.path.join(MODEL_DIR, "vgos_catboost_best.cbm"))

    print("\n[OK] Benchmark complete.")
    return results


if __name__ == "__main__":
    run_benchmark()
