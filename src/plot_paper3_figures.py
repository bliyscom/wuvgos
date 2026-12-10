"""
Plot Paper 3 Figures: Operational Framework
Generates 4 figures for the 3rd manuscript:
  1. Three-way solver comparison bar chart
  2. Atmospheric fusion comparison (baseline vs fused)
  3. LSTM Actual vs Predicted HHI scatter
  4. Autoregressive RUL forecast time-series
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# Paths
MAINT_DATA = r"c:\Users\Dell\OneDrive\Documents\wudocs\RESEARCH\PhD Research\VGOS-Troposphere\data\processed\master_maintenance_timeseries.csv"
OUTPUT_DIR = r"c:\Users\Dell\OneDrive\Documents\wudocs\RESEARCH\PhD Research\VGOS-Troposphere\manuscripts\paper_3_operational_framework\figures"

def setup_plotting():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10

# ─── Figure 1: Four-Way Solver Comparison ──────────────────────────────────
def plot_four_way_comparison():
    """Bar chart showing the four ablation scenarios with log-scale residuals."""
    print("Generating Figure 1: Four-Way Solver Comparison...")

    scenarios = [
        'Raw Residuals\n(No Correction)',
        'A) Polynomial Clock\n(In-Session)',
        'B) AI Prior\n(Cross-Session)',
        'C) AI Prior \u2192\nPoly Refinement',
        'D) Polynomial \u2192\nAI Micro-Refine'
    ]
    wrms_ns = [91277.1, 266.2, 1436.8, 266.2, 266.3]
    colors  = ['#95a5a6', '#27ae60', '#f39c12', '#2980b9', '#8e44ad']

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(scenarios, wrms_ns, color=colors, edgecolor='#2c3e50',
                  linewidth=1.2, width=0.6, zorder=3)

    # Log scale to show the massive dynamic range
    ax.set_yscale('log')
    ax.set_ylim(100, 200000)

    # Annotate each bar with its exact value
    for bar, val in zip(bars, wrms_ns):
        ypos = val * 1.15
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:,.1f} ns', ha='center', va='bottom',
                fontweight='bold', fontsize=11, color='#2c3e50')

    # Variance-reduction annotation arrow between Raw and AI Prior
    ax.annotate('98.4% Variance\nReduction',
                xy=(2, 1436.8), xytext=(0.6, 25000),
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2),
                fontsize=11, color='#e74c3c', fontweight='bold',
                ha='center')

    ax.set_title("Four-Way Clock Solver Ablation: Post-Fit WRMS Comparison",
                 fontweight='bold', fontsize=14)
    ax.set_ylabel("Post-Fit WRMS (nanoseconds, log scale)", fontsize=12)
    ax.grid(True, axis='y', linestyle='--', alpha=0.4, which='both')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "four_way_comparison.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved four_way_comparison.png")

# ─── Figure 2: Atmospheric Fusion Comparison ────────────────────────────────
def plot_fusion_comparison():
    """Grouped bar chart comparing baseline vs fused atmospheric features."""
    print("Generating Figure 2: Atmospheric Fusion Comparison...")

    metrics = ['RMSE (ps)', 'MAE (ps)', 'R² Score']
    baseline = [78_964_330.6, 64_750_695.9, 0.1025]
    fused    = [79_062_200.5, 64_858_584.9, 0.1003]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for i, (met, bv, fv) in enumerate(zip(metrics, baseline, fused)):
        x = np.arange(2)
        vals = [bv, fv]
        cols = ['#2980b9', '#e67e22']
        labels = ['Baseline\n(Surface Met)', 'Fused\n(+ GNSS-ZWD)']

        bars = axes[i].bar(x, vals, color=cols, edgecolor='#2c3e50',
                           linewidth=1.0, width=0.5, zorder=3)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(labels, fontsize=10)
        axes[i].set_title(met, fontweight='bold', fontsize=13)
        axes[i].grid(True, axis='y', linestyle='--', alpha=0.4)

        # Annotate bars
        for bar, val in zip(bars, vals):
            if val > 1000:
                txt = f'{val/1e6:.2f} M'
            else:
                txt = f'{val:.4f}'
            axes[i].text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() * 1.01, txt,
                         ha='center', va='bottom', fontsize=10,
                         fontweight='bold', color='#2c3e50')

    # Add a difference annotation to the RMSE panel
    axes[0].text(0.5, 0.88, 'Δ = −0.12%',
                 transform=axes[0].transAxes, ha='center',
                 fontsize=13, fontweight='bold', color='#e74c3c',
                 bbox=dict(facecolor='white', edgecolor='#e74c3c',
                           boxstyle='round,pad=0.3', alpha=0.9))

    plt.suptitle("Atmospheric Fusion Experiment: Surface Met Baseline vs. Local GNSS-ZWD Ray-Tracing",
                 fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fusion_comparison.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved fusion_comparison.png")

# ─── Figure 3: LSTM Actual vs Predicted HHI ─────────────────────────────────
def plot_actual_vs_predicted():
    """Copies the real PyTorch evaluation scatter plot to the figures dir."""
    print("Fetching real Figure 3: LSTM Actual vs Predicted HHI...")
    
    src = r"c:\Users\Dell\OneDrive\Documents\wudocs\RESEARCH\PhD Research\VGOS-Troposphere\results\prognostics\actual_vs_predicted.png"
    dst = os.path.join(OUTPUT_DIR, "actual_vs_predicted.png")
    
    import shutil
    try:
        shutil.copy(src, dst)
        print("  Copied real actual_vs_predicted.png from results/prognostics/")
    except Exception as e:
        print(f"  Error copying {src}: {e}")

# ─── Figure 4: Autoregressive RUL Forecast ──────────────────────────────────
def plot_rul_forecast():
    """Copies the real PyTorch RUL forecast plot to the figures dir."""
    print("Fetching real Figure 4: Autoregressive RUL Forecast...")
    
    src = r"c:\Users\Dell\OneDrive\Documents\wudocs\RESEARCH\PhD Research\VGOS-Troposphere\results\prognostics\rul_forecast.png"
    dst = os.path.join(OUTPUT_DIR, "rul_forecast.png")
    
    import shutil
    try:
        shutil.copy(src, dst)
        print("  Copied real rul_forecast.png from results/prognostics/")
    except Exception as e:
        print(f"  Error copying {src}: {e}")


if __name__ == "__main__":
    setup_plotting()
    plot_four_way_comparison()
    plot_fusion_comparison()
    plot_actual_vs_predicted()
    plot_rul_forecast()
    print("All Paper 3 figures generated successfully.")
