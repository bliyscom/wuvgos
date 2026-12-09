#!/usr/bin/env python3
"""
Plotting Script: Global Geodetic Inversion Results & Repeatability
=================================================================
Visualizes:
  1. Post-fit delay residual WRMS comparison (ps) across Traditional, AI Prior, and Full Hybrid.
  2. Baseline Length Repeatability (BLR, mm) vs Baseline Length (km), showing scatter reduction towards GGOS 1 mm.
  3. Per-baseline repeatability improvement (%) bar chart.

Author:  Babey Dimla Tonny
Project: PhD Research - VGOS-Troposphere
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results/solver"
FIG_DIR = "reports/figures"
MANUSCRIPT_FIG_DIR = "manuscripts/paper_3_operational_framework/figures"

def plot_inversion_results():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(MANUSCRIPT_FIG_DIR, exist_ok=True)
    
    csv_path = os.path.join(RESULTS_DIR, "global_inversion_repeatability.csv")
    json_path = os.path.join(RESULTS_DIR, "global_inversion_summary.json")
    
    if not os.path.exists(csv_path) or not os.path.exists(json_path):
        print("Results not found yet. Please run geodetic_normal_solver.py first.")
        return
        
    df_blr = pd.read_csv(csv_path)
    with open(json_path, "r") as f:
        summary = json.load(f)
        
    print("Generating Publication Figures for Global Inversion...")
    
    # -------------------------------------------------------------
    # Figure 1: Post-fit Delay Residuals and Repeatability Overview
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    
    # Left: Post-Fit WRMS (ps)
    modes = ["Traditional\n(O-C)", "AI Prior\n(CatBoost)", "Full Hybrid\n(AI + LSTM HHI)"]
    wrms_vals = [
        summary["mean_postfit_wrms_ps"]["traditional"],
        summary["mean_postfit_wrms_ps"]["ai_prior"],
        summary["mean_postfit_wrms_ps"]["hybrid"],
    ]
    colors = ["#94a3b8", "#38bdf8", "#10b981"]
    
    bars = ax1.bar(modes, wrms_vals, color=colors, width=0.55, edgecolor="#1e293b", linewidth=1.2, zorder=3)
    ax1.set_ylabel("Post-Fit Delay Residual WRMS (ps)", fontsize=11, fontweight="bold")
    ax1.set_title("Global Post-Fit Delay Residual Precision", fontsize=12, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    
    for bar, val in zip(bars, wrms_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f} ps",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
                 
    # Right: Median Baseline Length Repeatability (mm)
    rep_vals = [
        summary["median_baseline_repeatability_mm"]["traditional"],
        summary["median_baseline_repeatability_mm"]["ai_prior"],
        summary["median_baseline_repeatability_mm"]["hybrid"],
    ]
    bars2 = ax2.bar(modes, rep_vals, color=colors, width=0.55, edgecolor="#1e293b", linewidth=1.2, zorder=3)
    ax2.axhline(1.0, color="#ef4444", linestyle=":", linewidth=1.8, label="GGOS 1.0 mm Goal", zorder=4)
    ax2.set_ylabel("Median Baseline Length Repeatability (mm)", fontsize=11, fontweight="bold")
    ax2.set_title("Network Coordinate Stability Across Sessions", fontsize=12, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax2.legend(loc="upper right", frameon=True)
    
    for bar, val in zip(bars2, rep_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.1, f"{val:.2f} mm",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
                 
    plt.tight_layout()
    fig1_path = os.path.join(FIG_DIR, "global_inversion_overview.png")
    fig.savefig(fig1_path, bbox_inches="tight")
    fig.savefig(os.path.join(MANUSCRIPT_FIG_DIR, "global_inversion_overview.png"), bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fig1_path}")
    
    # -------------------------------------------------------------
    # Figure 2: Baseline Repeatability vs Baseline Length (km)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    ax.scatter(df_blr["Length_km"], df_blr["BLR_Traditional_mm"], color="#94a3b8", alpha=0.7, s=65, label="Traditional (O-C)", edgecolors="none", zorder=3)
    ax.scatter(df_blr["Length_km"], df_blr["BLR_Hybrid_mm"], color="#0284c7", alpha=0.9, s=75, marker="D", label="Full Hybrid (CatBoost + LSTM HHI)", edgecolors="white", linewidth=0.8, zorder=4)
    
    # Trendlines
    z_trad = np.polyfit(df_blr["Length_km"], df_blr["BLR_Traditional_mm"], 1)
    p_trad = np.poly1d(z_trad)
    z_hyb = np.polyfit(df_blr["Length_km"], df_blr["BLR_Hybrid_mm"], 1)
    p_hyb = np.poly1d(z_hyb)
    
    x_grid = np.linspace(df_blr["Length_km"].min(), df_blr["Length_km"].max(), 100)
    ax.plot(x_grid, p_trad(x_grid), color="#64748b", linestyle="--", linewidth=1.5, label="Trend: Traditional")
    ax.plot(x_grid, p_hyb(x_grid), color="#0284c7", linestyle="-", linewidth=2.0, label="Trend: Full Hybrid")
    
    ax.axhline(1.0, color="#ef4444", linestyle=":", linewidth=2.0, label="GGOS 1.0 mm Goal")
    ax.set_xlabel("Baseline Length (km)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Baseline Length Repeatability (mm)", fontsize=11, fontweight="bold")
    ax.set_title("Multi-Session Baseline Length Repeatability (BLR) Scaling", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5)
    
    plt.tight_layout()
    fig2_path = os.path.join(FIG_DIR, "blr_vs_distance.png")
    fig.savefig(fig2_path, bbox_inches="tight")
    fig.savefig(os.path.join(MANUSCRIPT_FIG_DIR, "blr_vs_distance.png"), bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fig2_path}")
    
    print("Global Inversion Visualization Completed Successfully.")

if __name__ == "__main__":
    plot_inversion_results()
