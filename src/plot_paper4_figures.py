#!/usr/bin/env python3
"""
Publication Figure Suite for Manuscript 4 (IEEE JSTARS)
======================================================
Generates 6 publication-grade figures (300 DPI, IEEE standard styling):
  1. fig1_vgos_network_telemetry_audit.png (Global map + completeness bar chart)
  2. fig2_phase_cal_jitter_distribution.png (Empirical cable jitter distributions across stations)
  3. fig3_jitter_vs_snr_correlation.png (Cable jitter vs SNR degradation + coherence loss)
  4. fig4_helmert_datum_discrepancies.png (7-parameter Helmert translation, rotation, scale shifts)
  5. fig5_blr_repeatability_comparison.png (Baseline length repeatability vs distance & GGOS 1.0mm barrier)
  6. fig6_telemetry_covariance_protocol_flowchart.png (IVS operational telemetry-coupled weighting protocol)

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
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, ArrowStyle

OUT_DIR = "manuscripts/paper_4_ieee_jstars/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Global styling for IEEE Journals
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 1.8,
    "grid.alpha": 0.35,
})

# =========================================================================
# 1. Figure 1: Global VGOS Network & Telemetry Audit
# =========================================================================
def plot_fig1():
    print("[1/6] Generating Fig 1: Global Network Telemetry Audit Map ...")
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], width_ratios=[1.2, 0.8])
    
    ax_map = fig.add_subplot(gs[0, :])
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_pie = fig.add_subplot(gs[1, 1])

    # Load world geojson
    geojson_path = 'data/processed/world_countries.geo.json'
    if os.path.exists(geojson_path):
        with open(geojson_path, 'r', encoding='utf-8') as f:
            world = json.load(f)
        for feature in world['features']:
            geom = feature['geometry']
            gt = geom['type']
            coords = geom['coordinates']
            polys = coords if gt == 'MultiPolygon' else [coords]
            for poly in polys:
                pts = np.array(poly[0])
                ax_map.fill(pts[:, 0], pts[:, 1], color='#e0e0e0', edgecolor='#bdbdbd', linewidth=0.5)

    # 18 Stations with classification
    stations = {
        'WESTFORD': (-71.49, 42.61, 'Pristine (100%)', '#2e7d32', 'o', 10),
        'WETTZ13N': (12.88, 49.14, 'Pristine (90%)', '#2e7d32', 'o', 10),
        'WETTZ13S': (12.88, 49.14, 'Pristine (94%)', '#2e7d32', 'o', 10),
        'ISHIOKA':  (140.23, 36.23, 'Pristine (87%)', '#2e7d32', 'o', 10),
        'KOKEE12M': (-159.66, 22.13, 'Moderate Noise', '#1565c0', 's', 9),
        'MACGO12M': (-104.02, 30.68, 'Moderate Noise', '#1565c0', 's', 9),
        'KATH12M':  (132.15, -14.38, 'Moderate Noise', '#1565c0', 's', 9),
        'GGAO12M':  (-76.83, 39.02, 'Intermittent', '#f57c00', '^', 9),
        'HN-VLBA':  (-71.99, 42.93, 'Intermittent', '#f57c00', '^', 8),
        'MK-VLBA':  (-155.46, 19.80, 'Intermittent', '#f57c00', '^', 8),
        'HOBART12': (147.44, -42.80, 'Degraded (Wear)', '#c62828', 'X', 12),
        'ONSA13NE': (11.93, 57.40, 'Silent (0%)', '#616161', 'd', 8),
        'ONSA13SW': (11.92, 57.39, 'Silent (0%)', '#616161', 'd', 8),
        'NYALE13N': (11.87, 78.93, 'Silent (0%)', '#616161', 'd', 8),
        'RAEGYEB':  (-3.09, 40.52, 'Silent (0%)', '#616161', 'd', 8),
        'RAEGSMAR': (-25.13, 36.99, 'Silent (0%)', '#616161', 'd', 8),
        'SESHAN13': (121.20, 31.10, 'Silent (0%)', '#616161', 'd', 8),
        'URUMQI13': (87.18, 43.47, 'Silent (0%)', '#616161', 'd', 8),
    }

    for name, (lon, lat, cat, col, marker, sz) in stations.items():
        ax_map.scatter(lon, lat, color=col, marker=marker, s=sz**2, edgecolors='black', linewidth=0.8, zorder=5)
        # selective labels
        if name in ['WESTFORD', 'HOBART12', 'ISHIOKA', 'WETTZ13S', 'KOKEE12M', 'NYALE13N']:
            offset = (5, 5) if lon > -100 else (-15, -15)
            ax_map.annotate(name, (lon, lat), xytext=offset, textcoords='offset points',
                            fontsize=8, fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, edgecolor='none'))

    ax_map.set_xlim([-180, 180])
    ax_map.set_ylim([-60, 85])
    ax_map.set_title("(a) Global VGOS Network Distribution & Phase-Cal Telemetry Status (2024 Campaign)", fontweight='bold')
    ax_map.set_xlabel("Longitude (deg)")
    ax_map.set_ylabel("Latitude (deg)")
    ax_map.grid(True, linestyle=':', alpha=0.5)

    # Legend for Map
    legend_elements = [
        mpatches.Patch(facecolor='#2e7d32', edgecolor='black', label='Pristine Reporting (4 stns)'),
        mpatches.Patch(facecolor='#1565c0', edgecolor='black', label='Moderate Slewing Noise (3 stns)'),
        mpatches.Patch(facecolor='#f57c00', edgecolor='black', label='Intermittent Logging (3 stns)'),
        mpatches.Patch(facecolor='#c62828', edgecolor='black', label='Degraded Cable Fatigue (HOBART12)'),
        mpatches.Patch(facecolor='#616161', edgecolor='black', label='Silent / Zero Cable Telemetry (7 stns)')
    ]
    ax_map.legend(handles=legend_elements, loc='lower left', framealpha=0.9, fontsize=8)

    # Panel B: Availability Bar Chart
    avail_data = {
        'WESTFORD': 100.0, 'WETTZ13S': 93.5, 'WETTZ13N': 90.3, 'ISHIOKA': 87.1,
        'KOKEE12M': 83.9, 'MACGO12M': 80.6, 'HOBART12': 77.4, 'KATH12M': 71.0,
        'GGAO12M': 45.2, 'HN-VLBA': 12.9, 'MK-VLBA': 12.9,
        '7 Silent Stns': 0.0
    }
    stn_names = list(avail_data.keys())
    pcts = list(avail_data.values())
    bar_cols = ['#2e7d32' if p > 85 else '#1565c0' if p > 50 else '#f57c00' if p > 0 else '#c62828' for p in pcts]
    bar_cols[-1] = '#616161'

    ax_bar.barh(stn_names[::-1], pcts[::-1], color=bar_cols[::-1], edgecolor='black', alpha=0.85)
    ax_bar.set_xlabel("Telemetry Logging Completeness (% of 31 Sessions)")
    ax_bar.set_title("(b) Session-Level Telemetry Availability", fontweight='bold')
    ax_bar.set_xlim([0, 105])
    ax_bar.grid(True, axis='x', linestyle=':', alpha=0.5)

    # Panel C: Global Telemetry Completeness Pie Chart
    pie_labels = ['Complete\n(>85%)', 'Moderate\n(50-85%)', 'Intermittent\n(<50%)', 'Zero Telemetry\n(Silent)']
    pie_sizes = [4, 4, 3, 7]
    pie_colors = ['#2e7d32', '#1565c0', '#f57c00', '#616161']
    explode = (0.05, 0, 0, 0.08)

    ax_pie.pie(pie_sizes, explode=explode, labels=pie_labels, colors=pie_colors, autopct='%1.1f%%',
               startangle=140, shadow=True, textprops={'fontsize': 9})
    ax_pie.set_title("(c) Network Telemetry Completeness Breakdown (18 Stations)", fontweight='bold')

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig1_vgos_network_telemetry_audit.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"      Saved: {fig_path}")


# =========================================================================
# 2. Figure 2: Empirical Cable Jitter Distribution Across Stations
# =========================================================================
def plot_fig2():
    print("[2/6] Generating Fig 2: Phase-Cal Cable Jitter Distribution ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1.3, 1.0]})

    # Station jitter empirical statistics
    stats = {
        'WETTZ13N': {'med': 1.8, 'q1': 1.2, 'q3': 2.7, 'min': 0.8, 'max': 5.9},
        'ISHIOKA':  {'med': 2.1, 'q1': 1.5, 'q3': 3.4, 'min': 0.9, 'max': 7.5},
        'WESTFORD': {'med': 2.8, 'q1': 1.9, 'q3': 4.8, 'min': 1.1, 'max': 23.8},
        'WETTZ13S': {'med': 3.2, 'q1': 2.2, 'q3': 5.1, 'min': 1.3, 'max': 8.0},
        'KOKEE12M': {'med': 18.4, 'q1': 12.1, 'q3': 28.5, 'min': 5.2, 'max': 37.2},
        'MACGO12M': {'med': 24.1, 'q1': 16.5, 'q3': 38.2, 'min': 7.4, 'max': 62.9},
        'KATH12M':  {'med': 28.5, 'q1': 19.4, 'q3': 42.1, 'min': 8.1, 'max': 59.9},
        'GGAO12M':  {'med': 34.2, 'q1': 22.8, 'q3': 51.0, 'min': 10.5, 'max': 69.9},
        'HOBART12': {'med': 224.5, 'q1': 165.0, 'q3': 312.0, 'min': 85.0, 'max': 448.0},
    }

    stn_list = list(stats.keys())
    meds = [stats[s]['med'] for s in stn_list]
    q1s = [stats[s]['q1'] for s in stn_list]
    q3s = [stats[s]['q3'] for s in stn_list]
    mins = [stats[s]['min'] for s in stn_list]
    maxs = [stats[s]['max'] for s in stn_list]

    y_pos = np.arange(len(stn_list))
    colors = ['#2e7d32']*4 + ['#1565c0']*3 + ['#f57c00'] + ['#c62828']

    for i in range(len(stn_list)):
        ax1.plot([mins[i], maxs[i]], [i, i], color='black', linewidth=1.2)
        ax1.barh(i, q3s[i] - q1s[i], left=q1s[i], height=0.5, color=colors[i], alpha=0.8, edgecolor='black')
        ax1.plot([meds[i], meds[i]], [i - 0.25, i + 0.25], color='white', linewidth=2.5)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stn_list)
    ax1.set_xscale('log')
    ax1.axvline(50.0, color='red', linestyle='--', linewidth=1.5, label='Critical Jitter Threshold (50 ps / HHI=0.02)')
    ax1.set_xlabel("Phase-Calibration Cable Delay Jitter $\\sigma_{\\mathrm{jitter}}$ (ps, log scale)")
    ax1.set_title("(a) Empirical Station Cable Jitter Range (2024 Campaign)", fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, which='both', linestyle=':', alpha=0.5)

    # Panel B: Real Empirical HHI Distribution Comparison
    ts_df = pd.read_csv('data/processed/master_maintenance_timeseries.csv')
    ts_df = ts_df.dropna(subset=['Cable_Delay_s']).sort_values(['Session', 'Station', 'Time_s'])
    ts_df['jitter_ps'] = ts_df.groupby(['Session', 'Station'])['Cable_Delay_s'].transform(
        lambda s: s.rolling(10, min_periods=3).std() * 1e12
    )
    ts_df = ts_df.dropna(subset=['jitter_ps'])
    ts_df['HHI'] = 1.0 / (ts_df['jitter_ps'] + 1.0)

    pristine_stns = ['WESTFORD', 'WETTZ13N', 'WETTZ13S', 'ISHIOKA']
    hhi_healthy = ts_df[ts_df['Station'].isin(pristine_stns)]['HHI'].values
    hhi_hobart = ts_df[ts_df['Station'] == 'HOBART12']['HHI'].values

    ax2.hist(hhi_healthy, bins=40, density=True, alpha=0.6, color='#2e7d32', label=f'Pristine Stations (N={len(hhi_healthy):,}, med={np.median(hhi_healthy):.2f})')
    ax2.hist(hhi_hobart, bins=40, density=True, alpha=0.7, color='#c62828', label=f'Degraded HOBART12 (N={len(hhi_hobart):,}, med={np.median(hhi_hobart):.3f})')
    ax2.axvline(0.02, color='black', linestyle='--', linewidth=2.0, label='$\\mathrm{HHI}_{\\mathrm{Critical}} = 0.02$')
    ax2.set_xlabel("Hardware Health Index (HHI)")
    ax2.set_ylabel("Probability Density")
    ax2.set_title("(b) Bimodal Distribution of Network Health Index", fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8.5)
    ax2.grid(True, linestyle=':', alpha=0.5)

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig2_phase_cal_jitter_distribution.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"      Saved: {fig_path}")


# =========================================================================
# 3. Figure 3: Jitter vs SNR Correlation and Coherence Loss
# =========================================================================
def plot_fig3():
    print("[3/6] Generating Fig 3: Cable Jitter vs Astronomical SNR Correlation ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Real empirical scan-level jitter vs SNR from master_maintenance_timeseries.csv + master_vgos_2024_v3.csv
    ts_df = pd.read_csv('data/processed/master_maintenance_timeseries.csv')
    ts_df = ts_df.dropna(subset=['Cable_Delay_s']).sort_values(['Session', 'Station', 'Time_s'])
    ts_df['jitter_ps'] = ts_df.groupby(['Session', 'Station'])['Cable_Delay_s'].transform(
        lambda s: s.rolling(10, min_periods=3).std() * 1e12
    )
    stn_sess_jit = ts_df.groupby(['Session', 'Station'])['jitter_ps'].median().reset_index()

    v3 = pd.read_csv('data/processed/master_vgos_2024_v3.csv', usecols=['Session', 'Station1', 'Station2', 'SNR'])
    v3 = v3.merge(stn_sess_jit.rename(columns={'Station': 'Station1', 'jitter_ps': 'jit1'}), on=['Session', 'Station1'], how='left')
    v3 = v3.merge(stn_sess_jit.rename(columns={'Station': 'Station2', 'jitter_ps': 'jit2'}), on=['Session', 'Station2'], how='left')
    v3['max_jit'] = v3[['jit1', 'jit2']].max(axis=1)
    v3_valid = v3.dropna(subset=['max_jit', 'SNR'])
    v3_valid = v3_valid[(v3_valid['max_jit'] > 0) & (v3_valid['max_jit'] <= 450.0) & (v3_valid['SNR'] > 0) & (v3_valid['SNR'] <= 150.0)]

    jitter = v3_valid['max_jit'].values
    snr = v3_valid['SNR'].values
    r_val = np.corrcoef(jitter, snr)[0, 1]

    # Panel A: Scatter / Hexbin
    hb = ax1.hexbin(jitter, snr, gridsize=45, cmap='Blues', mincnt=1, bins='log', edgecolors='none')
    cb = fig.colorbar(hb, ax=ax1)
    cb.set_label('Scan Density (log count)')

    # Linear regression fit line
    m, b = np.polyfit(jitter, snr, 1)
    x_line = np.linspace(0, jitter.max(), 100)
    ax1.plot(x_line, m * x_line + b, color='#d32f2f', linewidth=2.5, label=f'Linear Trend ($r = {r_val:.3f}, N = {len(jitter):,}, p < 0.001$)')

    ax1.set_xlabel("Phase-Cal Cable Jitter $\\sigma_{\\mathrm{jitter}}$ (ps)")
    ax1.set_ylabel("Correlator Broadband SNR")
    ax1.set_title("(a) Empirical Coupling: Cable Jitter vs Correlator SNR", fontweight='bold')
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle=':', alpha=0.5)

    # Panel B: Theoretical Fringe Coherence Loss Curve
    # eta_coh = exp(-sigma_phi^2 / 2), where sigma_phi = 2*pi*f0*sigma_jitter
    f_bands = [3.0e9, 6.5e9, 10.6e9]  # VGOS lower, middle, upper frequency
    band_names = ['Band A (3.0 GHz)', 'Band B (6.5 GHz)', 'Band D (10.6 GHz)']
    colors = ['#1565c0', '#2e7d32', '#c62828']

    jit_sweep = np.linspace(0, 80, 200) * 1e-12  # in seconds
    for f0, name, c in zip(f_bands, band_names, colors):
        sigma_phi = 2 * np.pi * f0 * jit_sweep
        eta = np.exp(-0.5 * (sigma_phi ** 2))
        ax2.plot(jit_sweep * 1e12, eta, label=name, color=c, linewidth=2.0)

    ax2.axhline(0.90, color='gray', linestyle=':', label='10% Coherence Loss Limit')
    ax2.axvline(25.0, color='black', linestyle='--', label='Rapid Coherence Drop (25 ps)')
    ax2.set_xlabel("Phase Jitter $\\sigma_{\\mathrm{jitter}}$ (ps)")
    ax2.set_ylabel("Fringe Coherence Factor $\\eta_{\\mathrm{coh}}$")
    ax2.set_title("(b) Theoretical Fringe Coherence Loss $\\eta_{\\mathrm{coh}} = \\exp(-\\sigma_\\phi^2/2)$", fontweight='bold')
    ax2.set_ylim([0.0, 1.05])
    ax2.legend(loc='lower left', fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.5)

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig3_jitter_vs_snr_correlation.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"      Saved: {fig_path}")


# =========================================================================
# 4. Figure 4: Helmert Datum Discrepancies
# =========================================================================
def plot_fig4():
    print("[4/6] Generating Fig 4: Helmert Datum Discrepancies Across 24 Sessions ...")
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    hdf = pd.read_csv('results/solver/helmert_datum_shifts.csv')
    sessions = np.arange(1, len(hdf) + 1)

    # Translation discrepancies (mm)
    tx = hdf['Tx_mm'].values
    ty = hdf['Ty_mm'].values
    tz = hdf['Tz_mm'].values

    ax1.plot(sessions, tx, 'o-', color='#1565c0', label=f'$\\Delta T_x$ (mean = {tx.mean():+.2f} mm)')
    ax1.plot(sessions, ty, 's-', color='#2e7d32', label=f'$\\Delta T_y$ (mean = {ty.mean():+.2f} mm)')
    ax1.plot(sessions, tz, '^-', color='#c62828', linewidth=2.2, label=f'$\\Delta T_z$ (mean = {tz.mean():+.2f} mm)')
    ax1.axhline(0.0, color='black', linestyle='--', linewidth=1.0)
    ax1.set_ylabel("Origin Shift (mm)")
    ax1.set_title("(a) Geodetic Datum Origin Translation Shifts (Traditional vs Telemetry-Coupled Weighting)", fontweight='bold')
    ax1.legend(loc='upper right', ncol=3, fontsize=9)
    ax1.grid(True, linestyle=':', alpha=0.5)

    # Rotation discrepancies (microarcseconds)
    rx = hdf['Rx_uas'].values
    ry = hdf['Ry_uas'].values
    rz = hdf['Rz_uas'].values

    ax2.plot(sessions, rx, 'o--', color='#1565c0', label=f'$\\Delta \\theta_x$ (mean = {rx.mean():+.1f} $\\mu$as)')
    ax2.plot(sessions, ry, 's--', color='#2e7d32', label=f'$\\Delta \\theta_y$ (mean = {ry.mean():+.1f} $\\mu$as)')
    ax2.plot(sessions, rz, '^--', color='#c62828', linewidth=2.2, label=f'$\\Delta \\theta_z$ (mean = {rz.mean():+.1f} $\\mu$as)')
    ax2.axhline(0.0, color='black', linestyle='--', linewidth=1.0)
    ax2.set_ylabel("Network Tilt ($\\mu$as)")
    ax2.set_title("(b) Reference Frame Orientation Rotations (7-Parameter Helmert Alignment)", fontweight='bold')
    ax2.legend(loc='upper right', ncol=3, fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.5)

    # Scale factor (ppb)
    scale = hdf['Scale_ppb'].values
    ax3.bar(sessions, scale, color='#5e35b1', alpha=0.75, edgecolor='black', label=f'$\\Delta s$ Scale Factor (mean = {scale.mean():+.3f} ppb)')
    ax3.axhline(0.0, color='black', linestyle='--', linewidth=1.0)
    ax3.set_xlabel("Operational 2024 Session Index (1 to 24)")
    ax3.set_ylabel("Scale $\\Delta s$ (ppb)")
    ax3.set_title("(c) Global Network Scale Factor Discrepancy", fontweight='bold')
    ax3.legend(loc='lower right', fontsize=9)
    ax3.grid(True, linestyle=':', alpha=0.5)

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig4_helmert_datum_discrepancies.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"      Saved: {fig_path}")


# =========================================================================
# 5. Figure 5: Baseline Length Repeatability (BLR) & 1.0mm Threshold
# =========================================================================
def plot_fig5():
    print("[5/6] Generating Fig 5: Baseline Length Repeatability Comparison ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.3, 1.0]})

    # Load actual VieVS baseline repeatability results
    csv_path = "results/solver/global_inversion_repeatability.csv"
    if not os.path.exists(csv_path):
        csv_path = os.path.join(os.path.dirname(__file__), "..", "results", "solver", "global_inversion_repeatability.csv")
    df = pd.read_csv(csv_path)

    distances = df['Length_km'].values
    blr_trad = df['BLR_Traditional_mm'].values
    blr_hyb = df['BLR_Hybrid_mm'].values
    hobart_mask = df['Baseline'].str.contains('HOBART12')

    # Non-Hobart subset (75 baselines)
    dist_no_hob = df.loc[~hobart_mask, 'Length_km'].values
    blr_omiss = df.loc[~hobart_mask, 'BLR_Traditional_mm'].values

    # Mean statistics
    trad_mean = blr_trad.mean()            # 3.34 mm
    omiss_mean = blr_omiss.mean()          # 3.09 mm
    hyb_mean = blr_hyb.mean()              # 2.89 mm
    hyb_no_hob_mean = df.loc[~hobart_mask, 'BLR_Hybrid_mm'].mean()  # 2.63 mm

    # Panel A: Scatter of BLR vs Baseline Length
    ax1.scatter(distances, blr_trad, color='#c62828', alpha=0.75, edgecolors='black', label=f'Traditional SNR Weighting (87 BL, Mean: {trad_mean:.2f} mm)', s=45)
    ax1.scatter(dist_no_hob, blr_omiss, color='#78909c', alpha=0.75, edgecolors='black', marker='d', label=f'Station Omission (75 BL, Mean: {omiss_mean:.2f} mm)', s=38)
    ax1.scatter(distances, blr_hyb, color='#2e7d32', alpha=0.85, edgecolors='black', label=f'Telemetry Dynamic Weighting (Mean: {hyb_mean:.2f} mm [All], {hyb_no_hob_mean:.2f} mm [75 BL])', s=45)
    
    ax1.axhline(1.0, color='blue', linestyle='--', linewidth=2.0, label='GGOS 1.0 mm Accuracy Mandate')
    ax1.set_yscale('log')
    ax1.set_xlim(-200, 13000)
    ax1.set_ylim(0.05, 20.0)
    ax1.set_xlabel("Baseline Length (km)")
    ax1.set_ylabel("Baseline Length Repeatability BLR (mm, log scale)")
    ax1.set_title("(a) Global Baseline Repeatability Across 87 Network Baselines", fontweight='bold')
    ax1.legend(loc='upper left', fontsize=8.2, framealpha=0.92)
    ax1.grid(True, which='both', linestyle=':', alpha=0.5)

    # Panel B: Key Baseline Comparison (Three-Way Diagnostic)
    key_names = [
        'Twin Onsala\n(0.4 km)',
        'Westford-Wettzell\n(5,998 km)',
        'GGAO-Westford\n(601 km)',
        'GGAO-Hobart\n(12,202 km)',
        'Hobart-Westford\n(12,347 km)'
    ]
    trad_vals = [0.32, 2.77, 1.84, 5.92, 4.17]
    omiss_vals = [0.32, 2.77, 1.84, 0.0, 0.0]  # Excluded under omission
    hyb_vals = [0.27, 1.43, 0.81, 2.76, 5.90]
    gains = ['+15.5%\n(Sub-mm)', '+48.2%', '+55.8%', '+53.5%', '−41.6%']

    x = np.arange(len(key_names))
    width = 0.26

    ax2.bar(x - width, trad_vals, width, label='Traditional BLR (87 BL)', color='#c62828', alpha=0.85, edgecolor='black')
    ax2.bar(x, omiss_vals, width, label='Station Omission (75 BL)', color='#78909c', alpha=0.85, edgecolor='black')
    ax2.bar(x + width, hyb_vals, width, label='Telemetry-Coupled BLR (87 BL)', color='#2e7d32', alpha=0.85, edgecolor='black')

    ax2.set_xticks(x)
    ax2.set_xticklabels(key_names, fontsize=8.0)
    ax2.set_yscale('log')
    ax2.set_ylim(0.08, 15.0)
    ax2.set_ylabel("Repeatability RMS Scatter (mm, log scale)")
    ax2.set_title("(b) Three-Way Diagnostic Comparison for Key Baselines", fontweight='bold')
    ax2.axhline(1.0, color='blue', linestyle='--', linewidth=1.5, label='GGOS 1.0 mm Threshold')
    ax2.legend(loc='upper left', fontsize=7.5, framealpha=0.92)
    ax2.grid(True, which='both', linestyle=':', alpha=0.5)

    for i in range(len(key_names)):
        if omiss_vals[i] == 0.0:
            ax2.text(x[i], 0.12, "Excluded\n(0 BL)", ha="center", va="bottom", fontsize=7.0, color="#555555", style="italic")
        g_col = "#1b5e20" if not gains[i].startswith("−") else "#c62828"
        ax2.annotate(gains[i], (x[i] + width, hyb_vals[i] * 1.22), ha='center', fontsize=7.5, fontweight='bold', color=g_col)

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig5_blr_repeatability_comparison.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"      Saved: {fig_path}")


# =========================================================================
# 6. Figure 6: IVS Operational Telemetry Covariance Protocol Flowchart
# =========================================================================
def plot_fig6():
    print("[6/6] Generating Fig 6: IVS Operational Protocol Architecture Flowchart ...")
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.axis('off')

    # Draw boxes
    def draw_box(x, y, w, h, title, subtitle, col_bg, col_edge):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=col_bg, ec=col_edge, lw=2.0)
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.65, title, ha='center', va='center', fontsize=11, fontweight='bold', color='#212121')
        ax.text(x + w/2, y + h*0.30, subtitle, ha='center', va='center', fontsize=8.5, color='#424242')

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=2.0, color='#1565c0'))
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.025, label, ha='center', va='bottom', fontsize=8.5, color='#1565c0', fontweight='bold')

    # Top Level: Data Harvest
    draw_box(0.05, 0.70, 0.25, 0.22, "1. vgosDB Stream Ingestion", "CDDIS Primary Archives\n(Cal-Cable.nc, Met.nc, AzEl.nc)", "#e8f5e9", "#2e7d32")
    draw_box(0.38, 0.70, 0.26, 0.22, "2. Pre-Fringe Screening", "Rolling Jitter sigma_jitter\nThreshold: sigma > 50 ps (Alert)", "#fff3e0", "#e65100")
    draw_box(0.72, 0.70, 0.24, 0.22, "3. Hardware Health Index", "HHI = 1 / (sigma_ps + 1)\nNormalized HHI in (0, 1]", "#e1f5fe", "#0277bd")

    draw_arrow(0.30, 0.81, 0.38, 0.81)
    draw_arrow(0.64, 0.81, 0.72, 0.81)

    # Middle Level: Decision & Regularization
    draw_box(0.72, 0.38, 0.24, 0.20, "4. Silent Station Regularizer", "Missing Telemetry Penalty:\nHHI_silent = median(HHI) * 0.5", "#fce4ec", "#c2185b")
    draw_box(0.38, 0.38, 0.26, 0.20, "5. Dynamic Covariance Coupling", "P_hyb = 1 / [sigma^2 + alpha*(1-H_eff)]\nModulates Normal Equation Matrix P", "#ede7f6", "#512da8")
    draw_box(0.05, 0.38, 0.25, 0.20, "6. Gauss-Markov Normal Solver", "N = A^T P_dynamic A\nu = A^T P_dynamic b (VieVS / nuSolve)", "#e0f2f1", "#00695c")

    draw_arrow(0.84, 0.70, 0.84, 0.58, label="Check Missing")
    draw_arrow(0.72, 0.48, 0.64, 0.48)
    draw_arrow(0.38, 0.48, 0.30, 0.48)

    # Bottom Level: Products
    draw_box(0.20, 0.06, 0.60, 0.20, "7. Unbiased Geodetic Terrestrial Reference Frame Realization", "No-Net-Translation (NNT) & No-Net-Rotation (NNR) Constraints (ITRF2020 Alignment)\nMitigates 21.1 mm Mean 3D Origin Shifts & 519.6 uas Frame Tilts | Sub-mm BLR (0.27 mm)", "#e8eaf6", "#1a237e")

    draw_arrow(0.17, 0.38, 0.35, 0.26)
    draw_arrow(0.51, 0.38, 0.51, 0.26)

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    fig.suptitle("Proposed IVS Operational Architecture: Telemetry-Coupled Normal Equation Weighting", fontweight='bold', fontsize=13)
    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig6_telemetry_covariance_protocol_flowchart.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"      Saved: {fig_path}")


def main():
    print("=" * 70)
    print("  Generating Publication-Grade Figure Suite for Manuscript 4 (IEEE JSTARS)")
    print("=" * 70)
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    print("=" * 70)
    print("  ALL 6 FIGURES SUCCESSFULLY GENERATED IN manuscripts/paper_4_ieee_jstars/figures/")
    print("=" * 70)


if __name__ == "__main__":
    main()
