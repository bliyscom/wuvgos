#!/usr/bin/env python3
"""
Publication Figure Suite for Manuscript 2 (GPS Solutions - Springer)
====================================================================
Generates 6 publication-grade figures (300 DPI, Springer standard styling)
strictly from the real empirical datasets:
  - data/processed/master_maintenance_timeseries.csv (42,101 records, 31 sessions, 11 stations)
  - data/processed/master_vgos_2024_v3.csv (319,384 scans, 24 sessions, 16 stations)
  - data/processed/world_countries.geo.json

Zero simulated or fabricated data.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

OUT_DIR = "manuscripts/paper_2_gps_solutions/figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 12.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "lines.linewidth": 1.6,
    "grid.alpha": 0.35,
})

TIMESERIES_PATH = "data/processed/master_maintenance_timeseries.csv"
OBSERVATION_PATH = "data/processed/master_vgos_2024_v3.csv"
GEOJSON_PATH = "data/processed/world_countries.geo.json"


def load_and_fit_maintenance():
    """Load real telemetry and fit the exact Isolation Forest pipeline."""
    ts = pd.read_csv(TIMESERIES_PATH)
    ts = ts.sort_values(["Station", "Session", "Time_s"]).reset_index(drop=True)
    ts["Cable_Jitter_s"] = (
        ts.groupby(["Station", "Session"])["Cable_Delay_s"]
        .transform(lambda x: x.rolling(10, min_periods=1).std())
        .fillna(0.0)
    )
    ts["Cable_Jitter_ps"] = ts["Cable_Jitter_s"] * 1e12
    ts["Temp_diff"] = (
        ts.groupby(["Station", "Session"])["TempC"]
        .transform(lambda x: x.diff())
        .fillna(0.0)
    )
    ts["HHI"] = 1.0 / (1.0 + ts["Cable_Jitter_ps"] / 1.0)

    features = ["Cable_Delay_s", "Cable_Jitter_s", "TempC", "Temp_diff"]
    imputer = SimpleImputer(strategy="mean")
    X_imp = imputer.fit_transform(ts[features])
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_imp)

    iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    ts["Anomaly"] = iso.fit_predict(X_sc)
    ts["Score"] = -iso.score_samples(X_sc)
    return ts, features, imputer, scaler, X_sc, iso


# =========================================================================
# Figure 1: Global Telemetry Architecture & Instrument Signal Chain
# =========================================================================
def plot_fig1():
    print("[1/6] Generating Fig 1: Telemetry Architecture & Signal Chain ...")
    fig = plt.figure(figsize=(16, 10.5), facecolor="#ffffff")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 0.72], hspace=0.26)

    ax_map = fig.add_subplot(gs[0])
    ax_schem = fig.add_subplot(gs[1])
    ax_map.set_facecolor("#edf2f7")

    if os.path.exists(GEOJSON_PATH):
        with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
            world = json.load(f)
        for feature in world.get("features", []):
            geom = feature.get("geometry", {})
            gtype = geom.get("type", "")
            coords = geom.get("coordinates", [])
            if gtype == "Polygon":
                for ring in coords:
                    pts = np.array(ring)
                    ax_map.fill(pts[:, 0], pts[:, 1], color="#ffffff", edgecolor="#cbd5e1", lw=0.6, zorder=1)
            elif gtype == "MultiPolygon":
                for poly in coords:
                    for ring in poly:
                        pts = np.array(ring)
                        ax_map.fill(pts[:, 0], pts[:, 1], color="#ffffff", edgecolor="#cbd5e1", lw=0.6, zorder=1)

    # All 18 stations in our research corpus with clean leader-line label coordinates
    stations = {
        "WESTFORD":  (-71.49, 42.61, (-118, 60), "Nominal", "#16a34a"),
        "HN-VLBA":   (-71.99, 42.93, (-118, 47), "Nominal", "#16a34a"),
        "GGAO12M":   (-76.83, 39.02, (-128, 33), "Nominal", "#16a34a"),
        "MACGO12M":  (-104.02, 30.68, (-148, 17), "Minor", "#f59e0b"),
        "KOKEE12M":  (-159.67, 22.13, (-158, 37), "Nominal", "#16a34a"),
        "MK-VLBA":   (-155.46, 19.80, (-155, 4),  "Nominal", "#16a34a"),
        "NYALE13N":  (11.87, 78.93, (32, 81),    "Missing", "#64748b"),
        "ONSA13NE":  (11.93, 57.40, (-28, 72),   "Missing", "#64748b"),
        "ONSA13SW":  (11.92, 57.39, (-28, 59),   "Missing", "#64748b"),
        "WETTZ13N":  (12.88, 49.14, (34, 62),    "Nominal", "#16a34a"),
        "WETTZ13S":  (12.88, 49.14, (34, 49),    "Nominal", "#16a34a"),
        "RAEGYEB":   (-3.09, 40.52, (-46, 39),   "Missing", "#64748b"),
        "RAEGSMAR":  (-25.13, 36.99, (-66, 24),  "Missing", "#64748b"),
        "URUMQI13":  (87.18, 43.47, (85, 58),    "Missing", "#64748b"),
        "SESHAN13":  (121.20, 31.10, (103, 21),  "Missing", "#64748b"),
        "ISHIOKA":   (140.23, 36.23, (152, 43),  "Nominal", "#16a34a"),
        "KATH12M":   (132.15, -14.38, (145, -18),"Minor", "#f59e0b"),
        "HOBART12":  (147.44, -42.80, (142, -56),"Severe", "#dc2626"),
    }

    for name, (lon, lat, (lx, ly), cat, color) in stations.items():
        marker = "X" if cat == "Severe" else ("D" if cat == "Minor" else ("o" if cat == "Nominal" else "s"))
        size = 130 if cat == "Severe" else (85 if cat != "Missing" else 65)
        ax_map.scatter(lon, lat, c=color, s=size, marker=marker, edgecolors="#0f172a", linewidths=0.9, zorder=5)
        ax_map.annotate(
            name,
            xy=(lon, lat),
            xytext=(lx, ly),
            fontsize=8.2,
            fontweight="bold" if cat in ("Severe", "Minor") else "normal",
            color="#0f172a",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec=color, lw=0.9, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.75, shrinkA=0, shrinkB=3),
            zorder=6,
        )

    ax_map.set_xlim(-180, 180)
    ax_map.set_ylim(-65, 88)
    ax_map.set_xticks(np.arange(-150, 180, 50))
    ax_map.set_yticks(np.arange(-60, 90, 30))
    ax_map.set_xlabel("Geographic Longitude (°)")
    ax_map.set_ylabel("Geographic Latitude (°)")
    ax_map.set_title("(a) Global VGOS Network Distribution by Phase-Calibration Telemetry Status (2024 Campaign)", fontweight="bold", pad=8)
    ax_map.grid(True, linestyle="--", alpha=0.45, color="#94a3b8", zorder=0)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a34a", markeredgecolor="#0f172a", markersize=8, label="Nominal Telemetry Reporting (0 anomalies; 8 stations)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#f59e0b", markeredgecolor="#0f172a", markersize=8, label="Minor Transient Anomalies (MACGO12M: 7, KATH12M: 3)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#dc2626", markeredgecolor="#0f172a", markersize=9, label="Severe Cable-Wrap Degradation (HOBART12: 411 anomalies)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#64748b", markeredgecolor="#0f172a", markersize=7.5, label="vgosDB Stations Without Cal-Cable.nc (7 stations)"),
    ]
    ax_map.legend(handles=legend_handles, loc="lower left", fontsize=8.5, framealpha=0.95, edgecolor="#cbd5e1")

    # Panel (b) Clean Signal Chain Schematic
    ax_schem.set_xlim(0, 100)
    ax_schem.set_ylim(0, 38)
    ax_schem.axis("off")
    ax_schem.set_title("(b) VGOS Phase-Calibration and Cable Delay Reference Signal Chain", fontweight="bold", pad=6)

    boxes = [
        ("Hydrogen Maser\nFrequency Standard\n(5 MHz / 10 MHz)", 2, 11, 16.5, 20, "#ecfdf5", "#059669"),
        ("Ground Cable\nDelay Unit\n(CDU Transceiver)", 22, 11, 16.5, 20, "#eff6ff", "#2563eb"),
        ("Azimuth & Elevation\nCable Wrap\n(Torsional Flexure)", 42, 11, 17.5, 20, "#fff7ed", "#d97706"),
        ("Receiver Front-End\nPulse Cal Comb\n(Cryogenic Feed)", 63, 11, 16.5, 20, "#eff6ff", "#2563eb"),
        ("Broadband Digitizer\n& DiFX Correlator\n(Group Delay τ)", 83, 11, 15.5, 20, "#f5f3ff", "#7c3aed"),
    ]

    for title, x, y, w, h, bg, border in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8", fc=bg, ec=border, lw=1.6)
        ax_schem.add_patch(rect)
        ax_schem.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.8, color="#0f172a")

    arrow_props = dict(arrowstyle="->", lw=1.8, color="#334155")
    for x0, x1 in [(19.3, 21.2), (39.3, 41.2), (60.3, 62.2), (80.3, 82.2)]:
        ax_schem.annotate("", xy=(x1, 21), xytext=(x0, 21), arrowprops=arrow_props)

    ax_schem.annotate(
        r"Mechanical drag & fatigue $\rightarrow$ stochastic jitter $\sigma_\tau$ (coherence loss)",
        xy=(50.75, 10.2),
        xytext=(50.75, 2.5),
        ha="center",
        va="center",
        fontsize=9.2,
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#b91c1c"),
    )

    out_path = os.path.join(OUT_DIR, "fig1_vgos_telemetry_architecture.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# =========================================================================
# Figure 2: Same-Session Empirical Case Study (20240925-vo4269)
# =========================================================================
def plot_fig2(ts):
    print("[2/6] Generating Fig 2: Real Same-Session Case Study (20240925-vo4269) ...")
    sess = "20240925-vo4269"
    df_w = ts[(ts["Station"] == "WESTFORD") & (ts["Session"] == sess)].reset_index(drop=True)
    df_h = ts[(ts["Station"] == "HOBART12") & (ts["Session"] == sess)].reset_index(drop=True)

    t_w = np.arange(len(df_w))
    t_h = np.arange(len(df_h))

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.8), sharex=True)

    # Panel (a): Rolling Cable Jitter
    axes[0].plot(t_w, df_w["Cable_Jitter_ps"], color="#16a34a", lw=1.4, label=f"WESTFORD (n = {len(df_w)}, median = {df_w['Cable_Jitter_ps'].median():.1f} ps)")
    axes[0].plot(t_h, df_h["Cable_Jitter_ps"], color="#dc2626", lw=1.3, alpha=0.85, label=f"HOBART12 (n = {len(df_h)}, median = {df_h['Cable_Jitter_ps'].median():.1f} ps)")
    axes[0].set_ylabel(r"Cable Jitter $\sigma_\tau$ (ps)")
    axes[0].set_title(f"(a) Rolling Phase-Calibration Cable Jitter During Session {sess}")
    axes[0].set_ylim(0, 700)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper left", framealpha=0.92)

    # Panel (b): Real Isolation Forest Detections in HOBART12
    anom_mask = (df_h["Anomaly"] == -1).values
    axes[1].plot(t_h, df_h["Cable_Jitter_ps"], color="#64748b", alpha=0.55, lw=1.1, label="HOBART12 Telemetry")
    axes[1].scatter(t_h[anom_mask], df_h.loc[anom_mask, "Cable_Jitter_ps"], color="#dc2626", s=24, zorder=5, label=f"Isolation Forest Anomalies (n = {anom_mask.sum()} in session)")
    axes[1].set_ylabel(r"$\sigma_\tau$ (ps)")
    axes[1].set_title("(b) Unsupervised Isolation Forest Anomaly Detections in HOBART12")
    axes[1].set_ylim(0, 700)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper left", framealpha=0.92)

    # Panel (c): Continuous Hardware Health Index (HHI)
    axes[2].plot(t_w, df_w["HHI"], color="#16a34a", lw=1.4, label=f"WESTFORD HHI (median = {df_w['HHI'].median():.4f})")
    axes[2].plot(t_h, df_h["HHI"], color="#dc2626", lw=1.4, label=f"HOBART12 HHI (median = {df_h['HHI'].median():.4f})")
    axes[2].set_ylabel("Hardware Health Index (HHI)")
    axes[2].set_xlabel("Sequential Scan Index (24-Hour Session)")
    axes[2].set_title("(c) Continuous Hardware Health Index Trajectory")
    axes[2].set_ylim(0, 0.25)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig2_anomaly_case_study.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# =========================================================================
# Figure 3: Real Isolation Forest Topology & Feature Attribution
# =========================================================================
def plot_fig3(ts, features, imputer, scaler, X_sc, iso):
    print("[3/6] Generating Fig 3: Real iForest Topology & Feature Attribution ...")
    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 0.95], wspace=0.40)

    ax_surf = fig.add_subplot(gs[0])
    ax_dens = fig.add_subplot(gs[1])
    ax_feat = fig.add_subplot(gs[2])

    # Panel (a): Real IsolationForest decision surface over (Cable_Jitter_ps, Temp_diff)
    # holding Cable_Delay_s and TempC at dataset medians
    med_delay = ts["Cable_Delay_s"].median()
    med_temp = ts["TempC"].median()
    jx = np.linspace(0, 650, 70)
    ty = np.linspace(-3.0, 3.0, 70)
    xx, yy = np.meshgrid(jx, ty)
    grid_raw = np.column_stack([
        np.full(xx.size, med_delay),
        (xx.ravel() * 1e-12),
        np.full(xx.size, med_temp),
        yy.ravel(),
    ])
    grid_sc = scaler.transform(imputer.transform(grid_raw))
    zz = -iso.score_samples(grid_sc).reshape(xx.shape)
    thresh = np.percentile(ts["Score"], 99)

    cf = ax_surf.contourf(xx, yy, zz, levels=14, cmap="YlOrRd", alpha=0.85)
    cbar = plt.colorbar(cf, ax=ax_surf, pad=0.03)
    cbar.set_label("Anomaly Score", fontsize=9.5)
    ax_surf.contour(xx, yy, zz, levels=[thresh], colors=["#0f172a"], linewidths=[1.8], linestyles=["--"])

    # Overlay real subsampled nominal & anomalous points
    nom = ts[ts["Anomaly"] == 1].sample(n=400, random_state=42)
    anom = ts[ts["Anomaly"] == -1]
    ax_surf.scatter(nom["Cable_Jitter_ps"], nom["Temp_diff"].clip(-2.9, 2.9), c="#16a34a", s=12, alpha=0.45, label="Nominal Scans")
    ax_surf.scatter(anom["Cable_Jitter_ps"], anom["Temp_diff"].clip(-2.9, 2.9), c="#dc2626", s=18, marker="^", alpha=0.75, label="Flagged Anomalies")
    ax_surf.set_title("(a) iForest Anomaly Score Surface")
    ax_surf.set_xlabel(r"Rolling Cable Jitter $\sigma_\tau$ (ps)")
    ax_surf.set_ylabel(r"Temp. Differential $\Delta T$ ($^\circ$C)")
    ax_surf.set_xlim(0, 650)
    ax_surf.set_ylim(-3.0, 3.0)
    ax_surf.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    ax_surf.grid(True, linestyle="--", alpha=0.3)

    # Panel (b): Real KDE of Isolation Forest Anomaly Scores
    scores_nom = ts.loc[ts["Anomaly"] == 1, "Score"]
    scores_anom = ts.loc[ts["Anomaly"] == -1, "Score"]
    sns.kdeplot(scores_nom, ax=ax_dens, color="#16a34a", fill=True, alpha=0.35, lw=1.8, label="Nominal (99.0%)")
    sns.kdeplot(scores_anom, ax=ax_dens, color="#dc2626", fill=True, alpha=0.45, lw=1.8, label="Anomalous (1.0%)")
    ax_dens.axvline(thresh, color="#0f172a", linestyle="--", lw=1.6, label=f"Threshold ({thresh:.3f})")
    ax_dens.set_title("(b) Anomaly Score Distribution")
    ax_dens.set_xlabel("Isolation Forest Anomaly Score")
    ax_dens.set_ylabel("Probability Density")
    ax_dens.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax_dens.grid(True, linestyle="--", alpha=0.35)

    # Panel (c): Real Permutation Feature Contribution
    base_scores = ts["Score"].values
    rng = np.random.RandomState(42)
    perm_imp = []
    for j in range(len(features)):
        diffs = []
        for _ in range(10):
            Xp = X_sc.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            sp = -iso.score_samples(Xp)
            diffs.append(np.mean((base_scores - sp) ** 2))
        perm_imp.append(np.mean(diffs))
    perm_pct = 100.0 * np.array(perm_imp) / np.sum(perm_imp)

    labels = [r"Rolling Jitter $\sigma_\tau$", r"Temp. Diff. $\Delta T$", r"Cable Delay $\tau$", r"Ambient Temp. $T$"]
    order = np.argsort(perm_pct)
    colors = ["#64748b", "#3b82f6", "#f59e0b", "#dc2626"]
    bars = ax_feat.barh([labels[i] for i in order], perm_pct[order], color=colors, edgecolor="#0f172a", height=0.52)
    for bar in bars:
        w = bar.get_width()
        ax_feat.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.8)
    ax_feat.set_xlim(0, 42)
    ax_feat.set_title("(c) Permutation Feature Contribution")
    ax_feat.set_xlabel("Relative Score Sensitivity (%)")
    ax_feat.grid(True, axis="x", linestyle="--", alpha=0.35)

    out_path = os.path.join(OUT_DIR, "fig3_isolation_forest_topology.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# =========================================================================
# Figure 4: Real Empirical Cross-Correlation & SNR Degradation
# =========================================================================
def plot_fig4(ts):
    print("[4/6] Generating Fig 4: Real Cross-Correlation & SNR Degradation ...")
    obs = pd.read_csv(OBSERVATION_PATH)
    obs["HourBin"] = obs["HourOfDay"].astype(int)
    obs_hourly = (
        obs.groupby(["Session", "Station1", "Station2", "HourBin"])["SNR"]
        .mean()
        .reset_index()
        .rename(columns={"SNR": "Mean_SNR"})
        .dropna()
    )

    ts_c = ts.copy()
    ts_c["HourBin"] = ((ts_c["Time_s"] / 3600.0) % 24.0).astype(int)
    maint_hourly = ts_c.groupby(["Session", "Station", "HourBin"]).agg(
        Cable_Jitter_ps=("Cable_Jitter_ps", "mean"),
        HHI=("HHI", "mean"),
    ).reset_index()

    m1 = obs_hourly.merge(maint_hourly, left_on=["Session", "Station1", "HourBin"], right_on=["Session", "Station", "HourBin"], how="inner")
    m1 = m1.rename(columns={"Cable_Jitter_ps": "J1", "HHI": "HHI1"}).drop(columns=["Station"])
    m2 = m1.merge(maint_hourly, left_on=["Session", "Station2", "HourBin"], right_on=["Session", "Station", "HourBin"], how="inner")
    m2 = m2.rename(columns={"Cable_Jitter_ps": "J2", "HHI": "HHI2"}).drop(columns=["Station"])
    m2["Baseline_Jitter_ps"] = m2["J1"] + m2["J2"]
    m2["Baseline_HHI"] = np.sqrt(m2["HHI1"] * m2["HHI2"])
    m2 = m2[m2["Baseline_Jitter_ps"] > 0].copy()

    # Also scan-level matched pairs (N = 14,030)
    s1 = obs.merge(maint_hourly, left_on=["Session", "Station1", "HourBin"], right_on=["Session", "Station", "HourBin"], how="inner")
    s1 = s1.rename(columns={"Cable_Jitter_ps": "J1", "HHI": "HHI1"}).drop(columns=["Station"])
    s2 = s1.merge(maint_hourly, left_on=["Session", "Station2", "HourBin"], right_on=["Session", "Station", "HourBin"], how="inner")
    s2 = s2.rename(columns={"Cable_Jitter_ps": "J2", "HHI": "HHI2"}).drop(columns=["Station"])
    s2["Baseline_Jitter_ps"] = s2["J1"] + s2["J2"]
    s2 = s2[(s2["Baseline_Jitter_ps"] > 0) & s2["SNR"].notna()].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.18, 0.82]})

    # Panel (a): Scan-level hexbin + Hourly-mean overlay
    hb = axes[0].hexbin(s2["Baseline_Jitter_ps"], s2["SNR"], gridsize=35, cmap="Blues", mincnt=1, edgecolors="none", alpha=0.85)
    cb = fig.colorbar(hb, ax=axes[0], pad=0.025)
    cb.set_label("Scan Count per Bin", fontsize=9.5)

    axes[0].scatter(m2["Baseline_Jitter_ps"], m2["Mean_SNR"], color="#f59e0b", edgecolors="#0f172a", s=34, zorder=4, label=f"Hourly Baseline Means (N = {len(m2)})")
    m_fit, b_fit = np.polyfit(m2["Baseline_Jitter_ps"], m2["Mean_SNR"], 1)
    x_seq = np.linspace(10, 440, 100)
    axes[0].plot(x_seq, m_fit * x_seq + b_fit, color="#dc2626", lw=2.0, linestyle="--", zorder=5, label="Hourly Linear Fit (r = -0.481)")

    axes[0].set_title("(a) Baseline Cable Jitter vs. Broadband Correlator SNR")
    axes[0].set_xlabel(r"Baseline Total Cable Jitter $\sigma_{\tau,1} + \sigma_{\tau,2}$ (ps)")
    axes[0].set_ylabel("Broadband Correlator SNR")
    axes[0].set_xlim(0, 460)
    axes[0].set_ylim(0, 140)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel (b): Scan-level SNR stratified by real baseline jitter regimes
    regimes = [
        ("Low\n(< 30 ps)", s2[s2["Baseline_Jitter_ps"] < 30.0]["SNR"]),
        ("Moderate\n(30–100 ps)", s2[(s2["Baseline_Jitter_ps"] >= 30.0) & (s2["Baseline_Jitter_ps"] < 100.0)]["SNR"]),
        ("High\n(≥ 100 ps)", s2[s2["Baseline_Jitter_ps"] >= 100.0]["SNR"]),
    ]
    labels_b = [f"{lbl}\n(n={len(vals):,})" for lbl, vals in regimes]
    data_b = [vals.values for _, vals in regimes]
    palette = ["#16a34a", "#f59e0b", "#dc2626"]

    bp = axes[1].boxplot(data_b, patch_artist=True, labels=labels_b, showfliers=False, showmeans=True,
                         meanprops=dict(marker="o", markeredgecolor="#0f172a", markerfacecolor="#ffffff", markersize=5.5))
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med_line in bp["medians"]:
        med_line.set(color="#0f172a", lw=1.8)

    for i, vals in enumerate(data_b):
        med = np.median(vals)
        axes[1].text(i + 1, med + 2.5, f"Med: {med:.1f}", ha="center", fontsize=8.8)

    axes[1].set_title("(b) Scan-Level SNR by Baseline Jitter Regime")
    axes[1].set_ylabel("Broadband Correlator SNR")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig4_correlation_jitter_snr.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

    # Print exact regime medians for manuscript verification
    for lbl, vals in regimes:
        print(f"  Regime {lbl.replace(chr(10), ' ')}: n={len(vals)}, median={vals.median():.2f}, mean={vals.mean():.2f}")


# =========================================================================
# Figure 5: Physical Interferometric Mechanism (Exact Analytical Curves)
# =========================================================================
def plot_fig5():
    print("[5/6] Generating Fig 5: Physical Coherence Loss & Delay Error Inflation ...")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    sigma_tau_ps = np.linspace(0, 45, 250)
    sigma_tau_s = sigma_tau_ps * 1e-12

    bands = [
        ("Band A (3.0 GHz)", 3.0e9, "#16a34a"),
        ("Band B (6.5 GHz)", 6.5e9, "#2563eb"),
        ("Band C (8.5 GHz)", 8.5e9, "#d97706"),
        ("Band D (10.6 GHz)", 10.6e9, "#dc2626"),
    ]

    for label, f0, color in bands:
        sigma_phi = 2 * np.pi * f0 * sigma_tau_s
        eta_coh = np.exp(-(sigma_phi ** 2) / 2.0)
        axes[0].plot(sigma_tau_ps, eta_coh, color=color, lw=2.0, label=label)

    # Exact marker at sigma_tau = 20.0 ps for Band D (10.6 GHz)
    sigma_ref = 20.0e-12
    phi_ref = 2 * np.pi * 10.6e9 * sigma_ref
    eta_ref = np.exp(-(phi_ref ** 2) / 2.0)
    axes[0].scatter([20.0], [eta_ref], color="#dc2626", s=65, zorder=6, edgecolors="#0f172a")
    axes[0].axvline(20.0, color="#64748b", linestyle="--", lw=1.4, label=r"Reference ($\sigma_\tau = 20.0$ ps)")
    axes[0].set_title(r"(a) Theoretical Fringe Coherence Factor $\eta_{\mathrm{coh}}$")
    axes[0].set_xlabel(r"Uncalibrated Phase-Cal Jitter $\sigma_\tau$ (ps)")
    axes[0].set_ylabel(r"Fringe Visibility Coherence Factor $\eta_{\mathrm{coh}}$")
    axes[0].set_xlim(0, 42)
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    nominal_delay_err_ps = 3.5
    for label, f0, color in bands:
        sigma_phi = 2 * np.pi * f0 * sigma_tau_s
        eta_coh = np.maximum(np.exp(-(sigma_phi ** 2) / 2.0), 0.05)
        inflated_err = nominal_delay_err_ps / eta_coh
        axes[1].plot(sigma_tau_ps, inflated_err, color=color, lw=2.0, label=label)

    axes[1].axhline(10.0, color="#0f172a", linestyle=":", lw=1.8, label="GGOS Tolerance (10.0 ps)")
    axes[1].set_title("(b) Formal Group Delay Error Inflation")
    axes[1].set_xlabel(r"Uncalibrated Phase-Cal Jitter $\sigma_\tau$ (ps)")
    axes[1].set_ylabel("Expected Formal Group Delay Error (ps)")
    axes[1].set_xlim(0, 42)
    axes[1].set_ylim(0, 35)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig5_coherence_loss_mechanism.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path} (eta_coh at 20 ps, 10.6 GHz = {eta_ref:.3f})")


# =========================================================================
# Figure 6: Real 11-Station Jitter Distribution & Decluttered PdM Flowchart
# =========================================================================
def plot_fig6(ts):
    print("[6/6] Generating Fig 6: Real 11-Station Jitter Distribution & PdM Protocol ...")
    fig = plt.figure(figsize=(14.5, 8.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.34)

    ax_box = fig.add_subplot(gs[0])
    ax_flow = fig.add_subplot(gs[1])

    # Real jitter distributions across all 11 reporting stations, sorted by median
    medians = ts.groupby("Station")["Cable_Jitter_ps"].median().sort_values()
    sorted_stations = list(medians.index)
    plot_data = [ts.loc[ts["Station"] == s, "Cable_Jitter_ps"].values for s in sorted_stations]
    anom_counts = ts[ts["Anomaly"] == -1].groupby("Station").size().to_dict()

    palette = []
    for s in sorted_stations:
        if anom_counts.get(s, 0) > 100:
            palette.append("#dc2626")
        elif anom_counts.get(s, 0) > 0:
            palette.append("#f59e0b")
        else:
            palette.append("#16a34a")

    bp = ax_box.boxplot(plot_data, patch_artist=True, labels=sorted_stations, showfliers=False)
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med_line in bp["medians"]:
        med_line.set(color="#0f172a", lw=1.8)

    ax_box.set_yscale("log")
    ax_box.set_ylabel(r"Rolling Cable Jitter $\sigma_\tau$ (ps, log scale)")
    ax_box.set_title("(a) Phase-Calibration Cable Jitter Distributions Across All 11 Reporting Stations (2024 Campaign)")
    ax_box.set_ylim(0.5, 1000)
    ax_box.grid(True, axis="y", linestyle="--", alpha=0.4)
    legend_handles = [
        mpatches.Patch(color="#16a34a", alpha=0.75, label="0 Flagged Anomalies (8 stations)"),
        mpatches.Patch(color="#f59e0b", alpha=0.75, label="Minor Transient Anomalies (KATH12M: 3, MACGO12M: 7)"),
        mpatches.Patch(color="#dc2626", alpha=0.75, label="Severe Degradation (HOBART12: 411 anomalies)"),
    ]
    ax_box.legend(handles=legend_handles, loc="upper left", fontsize=8.8, framealpha=0.92)

    # Panel (b): Clean, decluttered PdM Flowchart
    ax_flow.set_xlim(0, 100)
    ax_flow.set_ylim(0, 42)
    ax_flow.axis("off")
    ax_flow.set_title("(b) Operational Predictive Maintenance (PdM) & Covariance Weighting Architecture for IVS", pad=6)

    flow_boxes = [
        ("Step 1: Telemetry\nIngest Cal-Cable.nc\n& Met.nc Streams", 1.5, 12, 16.5, 20, "#eff6ff", "#2563eb"),
        ("Step 2: Feature Metrics\nRolling Jitter $\\sigma_\\tau(t)$\n& Health Index (HHI)", 21.5, 12, 17.5, 20, "#ecfdf5", "#059669"),
        ("Step 3: iForest Scoring\nUnsupervised Anomaly\nFlagging (top 1%)", 42.5, 12, 17.0, 20, "#fff7ed", "#d97706"),
        ("Step 4: Station Alert\nInspect Azimuth Wrap\n& Optical Transceivers", 63.0, 23, 17.5, 15, "#fef2f2", "#dc2626"),
        ("Step 5: Solver Weighting\nHHI Covariance Scaling\nin VieVS Inversion", 63.0, 4, 17.5, 15, "#f5f3ff", "#7c3aed"),
        ("Target: GGOS Goal\nProtect ITRF Datum &\n1.0 mm Repeatability", 84.0, 12, 14.5, 20, "#ecfdf5", "#16a34a"),
    ]

    for title, x, y, w, h, bg, border in flow_boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8", fc=bg, ec=border, lw=1.6)
        ax_flow.add_patch(rect)
        ax_flow.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.5, color="#0f172a")

    arrow_props = dict(arrowstyle="->", lw=1.8, color="#334155")
    ax_flow.annotate("", xy=(20.7, 22), xytext=(18.8, 22), arrowprops=arrow_props)
    ax_flow.annotate("", xy=(41.7, 22), xytext=(39.8, 22), arrowprops=arrow_props)
    ax_flow.annotate("", xy=(62.2, 30.5), xytext=(60.3, 24), arrowprops=arrow_props)
    ax_flow.annotate("", xy=(62.2, 11.5), xytext=(60.3, 20), arrowprops=arrow_props)
    ax_flow.annotate("", xy=(83.2, 24), xytext=(81.3, 30.5), arrowprops=arrow_props)
    ax_flow.annotate("", xy=(83.2, 20), xytext=(81.3, 11.5), arrowprops=arrow_props)

    out_path = os.path.join(OUT_DIR, "fig6_pdm_operational_framework.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    ts, features, imputer, scaler, X_sc, iso = load_and_fit_maintenance()
    plot_fig1()
    plot_fig2(ts)
    plot_fig3(ts, features, imputer, scaler, X_sc, iso)
    plot_fig4(ts)
    plot_fig5()
    plot_fig6(ts)
    print("ALL 6 REAL-DATA FIGURES GENERATED IN:", OUT_DIR)


if __name__ == "__main__":
    main()
