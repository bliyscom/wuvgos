#!/usr/bin/env python3
"""
Task 1: Corrected Geodetic Solver Integration & Four-Way Ablation
==================================================================
Implements a proper sequential geodetic solver pipeline with two AI models:
  - Model 1 (existing): Bulk clock prior (cross-session, real-time capable)
  - Model 2 (retrained): Micro-systematics refinement (post-polynomial)

Four-Way Ablation:
  A) Polynomial clock only (traditional baseline)
  B) AI clock prior only (Model 1, no polynomial - real-time use case)
  C) AI clock prior -> polynomial refinement (Model 1 initializes solver)
  D) Polynomial -> AI micro-refinement (Model 2 corrects post-fit residuals)

Author:  Babey Dimla Tonny
Project: PhD Research - VGOS-Troposphere
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")

# -----------------------------------------------
# Configuration
# -----------------------------------------------
DATA_PATH   = "data/processed/master_vgos_2024_v3.csv"
MODEL1_PATH = "models/vgos_catboost_best.cbm"       # Bulk clock prior
MODEL2_PATH = "models/vgos_catboost_postfit.cbm"     # Post-polynomial micro-systematics
RESULTS_DIR = "results/solver"
CLOCK_POLY_DEGREE = 2
C_LIGHT = 299_792_458.0  # m/s
SEED = 42
np.random.seed(SEED)


def wrms(residuals: np.ndarray) -> float:
    """Weighted Root Mean Square (uniform weights)."""
    return np.sqrt(np.mean(residuals ** 2))


# -----------------------------------------------
# 1. Feature Engineering
# -----------------------------------------------
def build_features(df: pd.DataFrame):
    """Exact replica of the feature engineering pipeline."""
    df = df.dropna().copy()

    df["DelayResidual"] = df["GroupDelay"] - df["DelayTheo"]

    df["Elev1_clip"] = np.clip(df["Elev1"], 0.0873, np.pi / 2)
    df["Elev2_clip"] = np.clip(df["Elev2"], 0.0873, np.pi / 2)
    df["MF1"] = 1.0 / np.sin(df["Elev1_clip"])
    df["MF2"] = 1.0 / np.sin(df["Elev2_clip"])
    df["MF_Diff"] = df["MF2"] - df["MF1"]
    df["MF_Mean"] = (df["MF1"] + df["MF2"]) / 2.0
    df["MF1_sq"] = df["MF1"] ** 2
    df["MF2_sq"] = df["MF2"] ** 2

    df["Temp_Diff"] = df["Temp2"] - df["Temp1"]
    df["Pres_Diff"] = df["Pres2"] - df["Pres1"]
    df["Hum_Diff"]  = df["Hum2"] - df["Hum1"]

    df["MF_Pres1"] = df["MF1"] * df["Pres1"]
    df["MF_Pres2"] = df["MF2"] * df["Pres2"]

    df["WetRef1"] = df["Hum1"] / (df["Temp1"] + 273.15)
    df["WetRef2"] = df["Hum2"] / (df["Temp2"] + 273.15)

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
    return X, y, num_features, cat_features, df


# -----------------------------------------------
# 2. Load AI Models and Generate Predictions
# -----------------------------------------------
def load_models_and_predict(df, X, num_features, cat_features):
    """Load both CatBoost models and generate predictions."""
    from catboost import CatBoostRegressor

    # Preprocessing
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         cat_features),
    ])
    X_processed = preprocessor.fit_transform(X)

    # --- Model 1: Bulk clock prior (existing) ---
    print("      Loading Model 1 (bulk clock prior)...")
    model1 = CatBoostRegressor()
    model1.load_model(MODEL1_PATH)
    preds1_ns = model1.predict(X_processed) * 1e9
    print(f"      Model 1 prediction WRMS: {wrms(preds1_ns):.1f} ns")

    # --- Model 2: Post-polynomial micro-systematics ---
    print("      Loading Model 2 (micro-systematics)...")
    model2 = CatBoostRegressor()
    model2.load_model(MODEL2_PATH)
    preds2_ns = model2.predict(X_processed)  # Already in ns (trained on PostFit_ns)
    print(f"      Model 2 prediction WRMS: {wrms(preds2_ns):.1f} ns")

    df["Residual_ns"] = (df["GroupDelay"] - df["DelayTheo"]) * 1e9
    df["Baseline"] = df["Station1"] + "-" + df["Station2"]
    df["AI_Prior_ns"] = preds1_ns
    df["AI_Micro_ns"] = preds2_ns

    return df


# -----------------------------------------------
# 3. Per-Session-Baseline Polynomial Clock Fit
# -----------------------------------------------
def fit_session_clocks(df, input_col, output_col):
    """
    For each session-baseline, fit a polynomial clock model via least squares.
    Adds output_col = input_col - polynomial.
    """
    df[output_col] = np.nan

    for (session, baseline), grp in df.groupby(["Session", "Baseline"]):
        idx = grp.index
        n = len(idx)
        if n < CLOCK_POLY_DEGREE + 2:
            df.loc[idx, output_col] = grp[input_col].values
            continue

        t = np.linspace(0, 1, n)
        y_vals = grp[input_col].values

        coeffs = np.polyfit(t, y_vals, CLOCK_POLY_DEGREE)
        clock_model = np.polyval(coeffs, t)
        df.loc[idx, output_col] = y_vals - clock_model

    return df


def fit_session_clocks_with_prior(df, residual_col, prior_col, output_col):
    """
    For each session-baseline, use the AI prior mean to initialize (center)
    the polynomial fit. The AI provides the bulk offset, the polynomial
    refines the temporal drift within the session.

    Steps:
      1. Compute AI prior mean for this group (the 'initialization')
      2. Subtract AI prior mean from residuals (center around AI estimate)
      3. Fit polynomial on centered residuals (captures drift relative to AI offset)
      4. Post-fit = centered_residual - polynomial
    """
    df[output_col] = np.nan

    for (session, baseline), grp in df.groupby(["Session", "Baseline"]):
        idx = grp.index
        n = len(idx)
        if n < CLOCK_POLY_DEGREE + 2:
            df.loc[idx, output_col] = grp[residual_col].values
            continue

        t = np.linspace(0, 1, n)
        y_raw = grp[residual_col].values
        ai_prior = grp[prior_col].values

        # Use AI to remove the bulk offset (per-group mean of AI prediction)
        ai_offset = np.mean(ai_prior)
        y_centered = y_raw - ai_offset

        # Fit polynomial on the centered residuals
        coeffs = np.polyfit(t, y_centered, CLOCK_POLY_DEGREE)
        clock_model = np.polyval(coeffs, t)
        df.loc[idx, output_col] = y_centered - clock_model

    return df


# -----------------------------------------------
# 4. Main Pipeline
# -----------------------------------------------
def main():
    print("=" * 70)
    print("  CORRECTED VGOS SOLVER: FOUR-WAY ABLATION COMPARISON")
    print("=" * 70)

    ns_to_mm = C_LIGHT * 1e-9 * 1e3

    # 1. Load data and generate predictions
    print("\n[1/5] Loading data and generating AI predictions...")
    df_raw = pd.read_csv(DATA_PATH)
    print(f"      Loaded {len(df_raw):,} observations.")

    X, y, num_features, cat_features, df = build_features(df_raw)
    df = load_models_and_predict(df, X, num_features, cat_features)

    raw_wrms = wrms(df["Residual_ns"].values)
    print(f"\n      Raw residual WRMS: {raw_wrms:.1f} ns")

    # ============================================================
    # FOUR-WAY ABLATION COMPARISON
    # ============================================================
    print("\n[2/5] Four-way ablation comparison...")

    # --- Scenario A: Polynomial clock on raw residuals (traditional) ---
    print("      A) Traditional polynomial clock (in-session)...")
    df = fit_session_clocks(df, "Residual_ns", "PostFit_A")
    wrms_A = wrms(df["PostFit_A"].dropna().values)
    print(f"         WRMS_A = {wrms_A:.1f} ns ({wrms_A * ns_to_mm:.1f} mm)")

    # --- Scenario B: AI clock prior only (no polynomial) ---
    print("      B) AI clock prior only (cross-session, real-time)...")
    df["Corrected_B"] = df["Residual_ns"] - df["AI_Prior_ns"]
    wrms_B = wrms(df["Corrected_B"].values)
    print(f"         WRMS_B = {wrms_B:.1f} ns ({wrms_B * ns_to_mm:.1f} mm)")

    # --- Scenario C: AI clock prior -> polynomial refinement ---
    #     AI provides the bulk offset initialization; polynomial refines drift
    print("      C) AI clock prior -> polynomial refinement...")
    df = fit_session_clocks_with_prior(
        df, "Residual_ns", "AI_Prior_ns", "PostFit_C"
    )
    wrms_C = wrms(df["PostFit_C"].dropna().values)
    print(f"         WRMS_C = {wrms_C:.1f} ns ({wrms_C * ns_to_mm:.1f} mm)")

    # --- Scenario D: Polynomial -> AI micro-refinement ---
    #     Traditional polynomial first, then AI Model 2 corrects remainder
    print("      D) Polynomial -> AI micro-refinement...")
    df["PostFit_D"] = df["PostFit_A"] - df["AI_Micro_ns"]
    wrms_D = wrms(df["PostFit_D"].dropna().values)
    print(f"         WRMS_D = {wrms_D:.1f} ns ({wrms_D * ns_to_mm:.1f} mm)")

    # Pre-fit AI reduction
    ai_reduction_pct = (1.0 - wrms_B / raw_wrms) * 100.0

    print(f"\n      ============================================")
    print(f"      FOUR-WAY SOLVER COMPARISON RESULTS")
    print(f"      ============================================")
    print(f"      Raw residuals (no correction):      {raw_wrms:.1f} ns")
    print(f"      ---")
    print(f"      A) Polynomial clock (in-session):   {wrms_A:.1f} ns "
          f"({wrms_A * ns_to_mm:.1f} mm)")
    print(f"      B) AI clock prior (cross-session):  {wrms_B:.1f} ns "
          f"({wrms_B * ns_to_mm:.1f} mm)")
    print(f"      C) AI prior -> poly refinement:      {wrms_C:.1f} ns "
          f"({wrms_C * ns_to_mm:.1f} mm)")
    print(f"      D) Poly -> AI micro-refinement:      {wrms_D:.1f} ns "
          f"({wrms_D * ns_to_mm:.1f} mm)")
    print(f"      ---")
    print(f"      AI pre-fit variance reduction:      {ai_reduction_pct:.1f}%")
    print(f"      ============================================")

    # Validation checks
    print(f"\n      === VALIDATION CHECKS ===")
    print(f"      C < A? {wrms_C < wrms_A} "
          f"({wrms_C:.1f} vs {wrms_A:.1f} ns)")
    print(f"      D <= A? {wrms_D <= wrms_A} "
          f"({wrms_D:.1f} vs {wrms_A:.1f} ns)")

    # ============================================================
    # 3. Per-baseline repeatability
    # ============================================================
    print("\n[3/5] Computing per-baseline repeatability...")
    records = []
    for baseline, grp in df.groupby("Baseline"):
        n_obs = len(grp)
        n_sessions = grp["Session"].nunique()

        pf_a = grp["PostFit_A"].dropna().values
        pf_d = grp["PostFit_D"].dropna().values

        if len(pf_a) < 3 or len(pf_d) < 3:
            continue

        w_a = wrms(pf_a)
        w_d = wrms(pf_d)
        improvement = (1.0 - w_d / w_a) * 100.0 if w_a > 0 else 0.0

        records.append({
            "Baseline": baseline,
            "N_obs": n_obs,
            "N_sessions": n_sessions,
            "WRMS_PolyOnly_ns": w_a,
            "WRMS_PolyAI_ns": w_d,
            "Improvement_pct": improvement,
            "WRMS_PolyOnly_mm": w_a * ns_to_mm,
            "WRMS_PolyAI_mm": w_d * ns_to_mm,
        })

    baseline_summary = pd.DataFrame(records).sort_values(
        "Improvement_pct", ascending=False
    ).reset_index(drop=True)

    print(f"      Computed repeatability for {len(baseline_summary)} baselines.")
    print(f"      Mean WRMS (Poly Only):   "
          f"{baseline_summary['WRMS_PolyOnly_ns'].mean():.2f} ns")
    print(f"      Mean WRMS (Poly + AI):   "
          f"{baseline_summary['WRMS_PolyAI_ns'].mean():.2f} ns")
    print(f"      Mean Improvement:        "
          f"{baseline_summary['Improvement_pct'].mean():.1f}%")

    # ============================================================
    # 4. Per-station repeatability
    # ============================================================
    print("\n[4/5] Computing per-station repeatability...")
    station_records = []
    stations = set(df["Station1"].unique()) | set(df["Station2"].unique())
    for station in sorted(stations):
        mask = (df["Station1"] == station) | (df["Station2"] == station)
        grp = df[mask]
        if len(grp) < 10:
            continue

        pf_a = grp["PostFit_A"].dropna().values
        pf_d = grp["PostFit_D"].dropna().values
        if len(pf_a) < 3:
            continue

        w_a = wrms(pf_a)
        w_d = wrms(pf_d)
        improvement = (1.0 - w_d / w_a) * 100.0 if w_a > 0 else 0.0

        station_records.append({
            "Station": station,
            "N_obs": len(grp),
            "WRMS_PolyOnly_ns": w_a,
            "WRMS_PolyAI_ns": w_d,
            "Improvement_pct": improvement,
        })

    station_summary = pd.DataFrame(station_records).sort_values(
        "Improvement_pct", ascending=False
    ).reset_index(drop=True)

    # ============================================================
    # 5. Save Results and Plots
    # ============================================================
    print("\n[5/5] Saving results and generating plots...")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    baseline_summary.to_csv(
        os.path.join(RESULTS_DIR, "baseline_repeatability.csv"), index=False
    )
    station_summary.to_csv(
        os.path.join(RESULTS_DIR, "station_repeatability.csv"), index=False
    )

    # -- Plot 1: Four-Way Comparison Bar Chart --
    fig, ax = plt.subplots(figsize=(11, 6))
    scenarios = [
        "Raw\n(No Correction)",
        "A) Polynomial\n(In-Session)",
        "B) AI Prior\n(Cross-Session)",
        "C) AI Prior ->\nPoly Refine",
        "D) Poly ->\nAI Micro-Refine",
    ]
    values = [raw_wrms, wrms_A, wrms_B, wrms_C, wrms_D]
    colors = ["#95a5a6", "#27ae60", "#f39c12", "#2980b9", "#8e44ad"]
    bars = ax.bar(scenarios, values, color=colors, edgecolor="#2c3e50",
                  linewidth=1.0, width=0.6, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(10, 200000)

    for bar, val in zip(bars, values):
        ypos = val * 1.2
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f"{val:,.1f} ns", ha="center", va="bottom",
                fontweight="bold", fontsize=10, color="#2c3e50")

    ax.set_title("Four-Way Solver Ablation: Corrected Sequential Pipeline",
                 fontweight="bold", fontsize=14)
    ax.set_ylabel("WRMS Residual (ns, log scale)", fontsize=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "four_way_comparison.png"), dpi=300)
    plt.close(fig)

    # -- Plot 2: Per-baseline improvement (Poly vs Poly+AI) --
    top = baseline_summary.head(20)
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(top))
    width = 0.35
    ax.bar(x - width / 2, top["WRMS_PolyOnly_ns"], width,
           label="A) Polynomial Only", color="#27ae60", alpha=0.8)
    ax.bar(x + width / 2, top["WRMS_PolyAI_ns"], width,
           label="D) Polynomial + AI Refinement", color="#8e44ad", alpha=0.8)
    ax.set_xlabel("Baseline")
    ax.set_ylabel("Post-fit WRMS (ns)")
    ax.set_title("Baseline Repeatability: Polynomial vs Poly+AI (Top 20 Improved)")
    ax.set_xticks(x)
    ax.set_xticklabels(top["Baseline"], rotation=45, ha="right", fontsize=7)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "baseline_repeatability.png"), dpi=150)
    plt.close(fig)

    # -- Plot 3: Station repeatability --
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(station_summary))
    width = 0.35
    ax.bar(x - width / 2, station_summary["WRMS_PolyOnly_ns"], width,
           label="A) Polynomial Only", color="#27ae60", alpha=0.8)
    ax.bar(x + width / 2, station_summary["WRMS_PolyAI_ns"], width,
           label="D) Polynomial + AI Refinement", color="#8e44ad", alpha=0.8)
    ax.set_xlabel("Station")
    ax.set_ylabel("WRMS (ns)")
    ax.set_title("Per-Station Residual WRMS: Polynomial vs Poly+AI Refinement")
    ax.set_xticks(x)
    ax.set_xticklabels(station_summary["Station"], rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "station_repeatability.png"), dpi=150)
    plt.close(fig)

    print(f"      Plots and CSVs saved to {RESULTS_DIR}/")

    # Save metrics
    metrics = {
        "raw_wrms_ns": float(raw_wrms),
        "scenario_A_poly_only_ns": float(wrms_A),
        "scenario_B_ai_prior_ns": float(wrms_B),
        "scenario_C_ai_prior_poly_ns": float(wrms_C),
        "scenario_D_poly_ai_micro_ns": float(wrms_D),
        "ai_prefit_reduction_pct": float(ai_reduction_pct),
        "scenario_A_mm": float(wrms_A * ns_to_mm),
        "scenario_B_mm": float(wrms_B * ns_to_mm),
        "scenario_C_mm": float(wrms_C * ns_to_mm),
        "scenario_D_mm": float(wrms_D * ns_to_mm),
        "validation_C_lt_A": bool(wrms_C < wrms_A),
        "validation_D_le_A": bool(wrms_D <= wrms_A),
        "n_baselines": len(baseline_summary),
        "n_sessions": int(df["Session"].nunique()),
        "n_observations": len(df),
    }
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n" + "=" * 70)
    print(f"  TASK 1 COMPLETE - CORRECTED SOLVER RESULTS")
    print(f"=" * 70)
    print(f"  Four-Way Comparison (Global WRMS):")
    print(f"    Raw:                          {raw_wrms:.1f} ns")
    print(f"    A) Polynomial (in-session):   {wrms_A:.1f} ns ({wrms_A * ns_to_mm:.1f} mm)")
    print(f"    B) AI prior (cross-session):  {wrms_B:.1f} ns ({wrms_B * ns_to_mm:.1f} mm)")
    print(f"    C) AI prior -> poly refine:    {wrms_C:.1f} ns ({wrms_C * ns_to_mm:.1f} mm)")
    print(f"    D) Poly -> AI micro-refine:    {wrms_D:.1f} ns ({wrms_D * ns_to_mm:.1f} mm)")
    print(f"\n  Validation:")
    print(f"    C < A: {wrms_C < wrms_A} ({wrms_C:.1f} < {wrms_A:.1f})")
    print(f"    D <= A: {wrms_D <= wrms_A} ({wrms_D:.1f} <= {wrms_A:.1f})")
    print(f"=" * 70)


if __name__ == "__main__":
    main()
