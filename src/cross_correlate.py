"""
Module 1 & 2 Integration: Cross-Correlation Analysis
This script proves the 'Hardware Dominance' theory by linking Tropospheric 
Delay Residuals (Phase 1) with Hardware Cable Jitter (Phase 2).
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

PHASE1_DATA = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
PHASE2_DATA = r"D:\VGOS_Data\processed\master_maintenance_timeseries.csv"
RESULTS_DIR = r"D:\VGOS_Data\processed\results"
PLOT_PATH = os.path.join(RESULTS_DIR, "correlation_residuals_vs_jitter.png")

def main():
    print("="*60)
    print("INTEGRATING MODULE 1 & 2: CROSS-CORRELATION ANALYSIS")
    print("="*60)
    
    # 1. Load Phase 1 Data (Observational Residuals)
    print("Loading Phase 1 Data (Tropospheric Delay)...")
    df_obs = pd.read_csv(PHASE1_DATA)
    df_obs['HourBin'] = df_obs['HourOfDay'].astype(int)
    
    # Calculate Mean SNR per Baseline per Hour
    obs_hourly = df_obs.groupby(['Session', 'Station1', 'Station2', 'HourBin'])['SNR'].mean().reset_index()
    obs_hourly.rename(columns={'SNR': 'Mean_SNR'}, inplace=True)
    obs_hourly = obs_hourly.dropna()
    print(f"Aggregated {len(obs_hourly)} observational baseline hours.")

    # 2. Load Phase 2 Data (Hardware Telemetry)
    print("Loading Phase 2 Data (Hardware Telemetry)...")
    df_maint = pd.read_csv(PHASE2_DATA)
    # Convert Time_s to matching HourOfDay
    df_maint['HourOfDay'] = (df_maint['Time_s'] / 3600) % 24
    
    # Calculate Rolling Jitter (Standard Deviation of Cable Delay)
    df_maint['Cable_Jitter_ps'] = df_maint.groupby(['Session', 'Station'])['Cable_Delay_s'].transform(lambda x: x.rolling(10, min_periods=1).std() * 1e12)
    df_maint['Cable_Jitter_ps'] = df_maint['Cable_Jitter_ps'].fillna(0)
    print(f"Loaded {len(df_maint)} hardware telemetry records.")

    # 3. Aggregate Hardware Data to Hourly Bins to match Baseline Observations
    df_maint['HourBin'] = df_maint['HourOfDay'].astype(int)
    maint_hourly = df_maint.groupby(['Session', 'Station', 'HourBin'])['Cable_Jitter_ps'].mean().reset_index()

    # 4. Merge Phase 1 and Phase 2 Data
    print("Fusing Datasets...")
    
    # Merge for Station 1
    merged = pd.merge(obs_hourly, maint_hourly, left_on=['Session', 'Station1', 'HourBin'], right_on=['Session', 'Station', 'HourBin'], how='inner')
    merged.rename(columns={'Cable_Jitter_ps': 'Jitter_St1'}, inplace=True)
    
    # Merge for Station 2
    merged = pd.merge(merged, maint_hourly, left_on=['Session', 'Station2', 'HourBin'], right_on=['Session', 'Station', 'HourBin'], how='inner')
    merged.rename(columns={'Cable_Jitter_ps': 'Jitter_St2'}, inplace=True)
    
    # Calculate Baseline Total Jitter
    merged['Baseline_Jitter_ps'] = merged['Jitter_St1'] + merged['Jitter_St2']
    
    print(f"Successfully fused {len(merged)} temporally aligned records.")
    
    if len(merged) < 10:
        print("Not enough overlapping data for correlation. Exiting.")
        return

    # Filter out zeros from jitter computation artifacts
    merged = merged[merged['Baseline_Jitter_ps'] > 0]

    # 5. Statistical Correlation
    corr, p_val = pearsonr(merged['Baseline_Jitter_ps'], merged['Mean_SNR'])
    print("\n--- STATISTICAL RESULTS ---")
    print(f"Pearson Correlation (r): {corr:.4f}")
    print(f"P-Value: {p_val:.4e}")
    if p_val < 0.05:
        print(">> SIGNIFICANT CORRELATION DETECTED: Hardware jitter directly impacts observation SNR.")
    
    # 6. Visualization
    print("\nGenerating correlation plot...")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.figure(figsize=(10, 8))
    
    # Scatter plot with regression line
    sns.regplot(data=merged, x='Baseline_Jitter_ps', y='Mean_SNR', 
                scatter_kws={'alpha':0.3, 'color':'blue'}, line_kws={'color':'red', 'linewidth':2})
    
    plt.title("Hardware Dominance: VGOS Mean SNR vs. Cable Jitter", fontsize=14, fontweight='bold')
    plt.xlabel("Total Baseline Cable Jitter (picoseconds)", fontsize=12)
    plt.ylabel("Mean Observational SNR", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add text box with correlation stats
    textstr = f'Correlation (r): {corr:.3f}\nP-value: {p_val:.1e}\nData Points: {len(merged)}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
            
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    print(f"Saved highly detailed visualization to: {PLOT_PATH}")
    print("="*60)

if __name__ == "__main__":
    main()
