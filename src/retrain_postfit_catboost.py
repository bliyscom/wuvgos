#!/usr/bin/env python3
"""
Retrain CatBoost on Post-Polynomial Residuals (Model 2: Micro-Systematics)
===========================================================================
This script:
  1. Loads raw data, computes per-session-baseline polynomial clock fit (degree 2).
  2. Generates PostFit residuals as the NEW target for CatBoost.
  3. Trains a CatBoost model using leave-one-session-out cross-validation.
  4. Saves the model as models/vgos_catboost_postfit.cbm.
  5. Reports out-of-sample metrics.

The resulting model predicts micro-systematics (~25-270 ns scale) rather than
bulk clock offsets (~91,000 ns), providing genuine atmospheric/hardware signal.

Author:  Babey Dimla Tonny
Project: PhD Research - VGOS-Troposphere
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

# -----------------------------------------------
# Configuration
# -----------------------------------------------
DATA_PATH = "data/processed/master_vgos_2024_v3.csv"
MODEL_OUT  = "models/vgos_catboost_postfit.cbm"
RESULTS_DIR = "results/retrain_postfit"
CLOCK_POLY_DEGREE = 2
SEED = 42
np.random.seed(SEED)


# -----------------------------------------------
# 1. Feature Engineering (same as solver_integration.py)
# -----------------------------------------------
def build_features(df: pd.DataFrame):
    """Exact replica of the feature engineering pipeline."""
    df = df.dropna().copy()

    # Elevation -> mapping-function
    df["Elev1_clip"] = np.clip(df["Elev1"], 0.0873, np.pi / 2)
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
    df["Hum_Diff"]  = df["Hum2"] - df["Hum1"]

    # Physics interaction
    df["MF_Pres1"] = df["MF1"] * df["Pres1"]
    df["MF_Pres2"] = df["MF2"] * df["Pres2"]

    # Wet-refractivity proxy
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

    return df, num_features, cat_features


# -----------------------------------------------
# 2. Per-Session-Baseline Polynomial Clock Fit
# -----------------------------------------------
def fit_polynomial_clocks(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each session-baseline group, fit a degree-2 polynomial clock model.
    Adds 'PostFit_ns' column = raw residual - polynomial clock model.
    Also flags ambiguity jumps (> 200 ns scan-to-scan).
    """
    df["Baseline"] = df["Station1"] + "-" + df["Station2"]
    df["Residual_ns"] = (df["GroupDelay"] - df["DelayTheo"]) * 1e9
    df["PostFit_ns"] = np.nan
    df["AmbiguityFlag"] = False

    n_jumps_total = 0

    for (session, baseline), grp in df.groupby(["Session", "Baseline"]):
        idx = grp.index
        n = len(idx)
        if n < CLOCK_POLY_DEGREE + 2:
            df.loc[idx, "PostFit_ns"] = grp["Residual_ns"].values
            continue

        y = grp["Residual_ns"].values
        t = np.linspace(0, 1, n)

        # Detect ambiguity jumps (> 200 ns scan-to-scan)
        if n > 1:
            diffs = np.abs(np.diff(y))
            jump_mask = np.zeros(n, dtype=bool)
            jump_indices = np.where(diffs > 200)[0]
            for ji in jump_indices:
                jump_mask[ji + 1] = True
            n_jumps = jump_mask.sum()
            n_jumps_total += n_jumps
            df.loc[idx[jump_mask], "AmbiguityFlag"] = True

        # Fit polynomial on clean scans only
        clean_mask = ~df.loc[idx, "AmbiguityFlag"].values
        if clean_mask.sum() < CLOCK_POLY_DEGREE + 2:
            # Not enough clean scans, fit on all
            coeffs = np.polyfit(t, y, CLOCK_POLY_DEGREE)
        else:
            t_clean = t[clean_mask]
            y_clean = y[clean_mask]
            coeffs = np.polyfit(t_clean, y_clean, CLOCK_POLY_DEGREE)

        clock_model = np.polyval(coeffs, t)
        df.loc[idx, "PostFit_ns"] = y - clock_model

    print(f"      Flagged {n_jumps_total} ambiguity jumps (> 200 ns).")
    return df


# -----------------------------------------------
# 3. Train CatBoost on Post-Fit Residuals (LOSO CV)
# -----------------------------------------------
def train_postfit_catboost(df, num_features, cat_features):
    """
    Train CatBoost to predict PostFit_ns (micro-systematics) using
    leave-one-session-out cross-validation to ensure cross-session validity.
    Final model is trained on all data.
    """
    from catboost import CatBoostRegressor

    # Remove ambiguity-flagged scans from training
    df_clean = df[~df["AmbiguityFlag"]].copy()
    print(f"      Training on {len(df_clean):,} clean scans "
          f"(removed {df['AmbiguityFlag'].sum():,} flagged scans).")

    X = df_clean[num_features + cat_features]
    y = df_clean["PostFit_ns"]
    sessions = df_clean["Session"]

    # Preprocessing
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         cat_features),
    ])

    # --- Leave-One-Session-Out Cross-Validation ---
    unique_sessions = sessions.unique()
    print(f"      Running LOSO CV across {len(unique_sessions)} sessions...")

    all_y_true = []
    all_y_pred = []

    for i, test_sess in enumerate(unique_sessions):
        train_mask = sessions != test_sess
        test_mask  = sessions == test_sess

        X_train = X[train_mask]
        y_train = y[train_mask]
        X_test  = X[test_mask]
        y_test  = y[test_mask]

        pp = ColumnTransformer(transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             cat_features),
        ])
        X_train_proc = pp.fit_transform(X_train)
        X_test_proc  = pp.transform(X_test)

        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=5,
            random_seed=SEED,
            verbose=0,
        )
        model.fit(X_train_proc, y_train)
        preds = model.predict(X_test_proc)

        all_y_true.extend(y_test.values.tolist())
        all_y_pred.extend(preds.tolist())

        if (i + 1) % 5 == 0 or i == len(unique_sessions) - 1:
            print(f"        Fold {i+1}/{len(unique_sessions)}: "
                  f"test RMSE = {np.sqrt(mean_squared_error(y_test, preds)):.2f} ns")

    # LOSO aggregate metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    loso_rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
    loso_mae  = mean_absolute_error(all_y_true, all_y_pred)
    loso_r2   = r2_score(all_y_true, all_y_pred)

    print(f"\n      === LOSO Cross-Validation Results ===")
    print(f"      RMSE: {loso_rmse:.2f} ns")
    print(f"      MAE:  {loso_mae:.2f} ns")
    print(f"      R²:   {loso_r2:.6f}")

    # --- Train final model on ALL data ---
    print(f"\n      Training final model on all {len(X):,} observations...")
    X_all_proc = preprocessor.fit_transform(X)

    final_model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=5,
        random_seed=SEED,
        verbose=0,
    )
    final_model.fit(X_all_proc, y)

    # Save model
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    final_model.save_model(MODEL_OUT)
    print(f"      Saved final model to {MODEL_OUT}")

    # Save LOSO metrics
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "target": "PostFit_ns (post-polynomial micro-systematics)",
        "loso_rmse_ns": float(loso_rmse),
        "loso_mae_ns": float(loso_mae),
        "loso_r2": float(loso_r2),
        "n_sessions": len(unique_sessions),
        "n_observations": len(df_clean),
        "n_ambiguity_flagged": int(df["AmbiguityFlag"].sum()),
        "poly_degree": CLOCK_POLY_DEGREE,
    }
    with open(os.path.join(RESULTS_DIR, "loso_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"      Metrics saved to {RESULTS_DIR}/loso_metrics.json")

    return final_model, preprocessor, metrics


# -----------------------------------------------
# Main
# -----------------------------------------------
def main():
    print("=" * 70)
    print("  RETRAIN CATBOOST ON POST-POLYNOMIAL RESIDUALS")
    print("=" * 70)

    # 1. Load data
    print("\n[1/3] Loading data...")
    df_raw = pd.read_csv(DATA_PATH)
    print(f"      Loaded {len(df_raw):,} observations.")

    # 2. Feature engineering
    print("\n[2/3] Engineering features and fitting polynomial clocks...")
    df, num_features, cat_features = build_features(df_raw)
    df = fit_polynomial_clocks(df)

    # Report post-fit stats
    pf = df["PostFit_ns"].dropna().values
    wrms_postfit = np.sqrt(np.mean(pf**2))
    print(f"      Global post-polynomial WRMS: {wrms_postfit:.2f} ns")
    print(f"      Post-fit std: {np.std(pf):.2f} ns")
    print(f"      Post-fit mean: {np.mean(pf):.4f} ns")

    # 3. Train CatBoost on post-fit residuals
    print("\n[3/3] Training CatBoost on post-polynomial residuals...")
    model, preprocessor, metrics = train_postfit_catboost(
        df, num_features, cat_features
    )

    print("\n" + "=" * 70)
    print("  RETRAINING COMPLETE")
    print("=" * 70)
    print(f"  Model saved: {MODEL_OUT}")
    print(f"  LOSO RMSE: {metrics['loso_rmse_ns']:.2f} ns")
    print(f"  LOSO R²:   {metrics['loso_r2']:.6f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
