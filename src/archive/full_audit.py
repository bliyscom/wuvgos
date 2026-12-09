"""
FULL REPRODUCIBILITY AUDIT — ALL MANUSCRIPT CLAIMS
====================================================
Tests every quantitative claim in Paper 1, reports what is 
reproducible and what must be corrected.

Author: Babey Dimla Tonny
Audit Date: 2026-05-11
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats
import warnings, os
warnings.filterwarnings('ignore')

MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
OUT_DIR = "reports/full_audit"
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# DATA LOADING & FEATURE ENGINEERING
# ============================================================
def build_features(df, include_station_ids=True):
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
    df["MF_Pres1"] = df["MF1"] * df["Pres1"]
    df["MF_Pres2"] = df["MF2"] * df["Pres2"]
    df["WetRef1"] = df["Hum1"] / (df["Temp1"] + 273.15)
    df["WetRef2"] = df["Hum2"] / (df["Temp2"] + 273.15)
    df["Hour_Sin"] = np.sin(2 * np.pi * df["HourOfDay"] / 24)
    df["Hour_Cos"] = np.cos(2 * np.pi * df["HourOfDay"] / 24)
    df["Baseline"] = df["Station1"] + "-" + df["Station2"]

    num_features = [
        "SNR", "MF1", "MF2", "MF_Diff", "MF_Mean", "MF1_sq", "MF2_sq",
        "Temp1", "Pres1", "Hum1", "Temp2", "Pres2", "Hum2",
        "MF_Pres1", "MF_Pres2", "WetRef1", "WetRef2", "Hour_Sin", "Hour_Cos"
    ]
    cat_features_list = ["Station1", "Station2"] if include_station_ids else []
    features = num_features + cat_features_list
    for col in ["Station1", "Station2"]:
        df[col] = df[col].astype(str)
    return df, features, cat_features_list

report = []
def log(msg):
    print(msg)
    report.append(msg)

log("=" * 70)
log("FULL REPRODUCIBILITY AUDIT — ALL MANUSCRIPT CLAIMS")
log("=" * 70)

df_raw = pd.read_csv(MASTER_CSV)
df, features, cat_features = build_features(df_raw, include_station_ids=True)
log(f"\nTotal observations after cleaning: {len(df)}")
log(f"Unique sessions: {df['Session'].nunique()}")
log(f"Unique stations: {pd.concat([df['Station1'], df['Station2']]).nunique()}")

# ============================================================
# TEST 1: HOLD-OUT R² AND RMSE (TABLE 1)
# ============================================================
log("\n" + "=" * 70)
log("TEST 1: Hold-Out Benchmark (Table 1 claims)")
log("=" * 70)

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    df[features], df["DelayResidual"], df.index, test_size=0.2, random_state=42
)

log("\nTraining CatBoost (with Station IDs)...")
model_full = CatBoostRegressor(
    iterations=1000, learning_rate=0.05, depth=7,
    verbose=0, random_seed=42, cat_features=cat_features
)
model_full.fit(X_train, y_train)
preds_full = model_full.predict(X_test)

r2_full = r2_score(y_test, preds_full)
rmse_full = np.sqrt(mean_squared_error(y_test, preds_full)) * 1e12
mae_full = mean_absolute_error(y_test, preds_full) * 1e12

log(f"  Residual R²:   {r2_full:.6f}   (Paper claims: 0.9997)")
log(f"  Residual RMSE: {rmse_full:.1f} ps  (Paper claims: 15.7 ps)")
log(f"  Residual MAE:  {mae_full:.1f} ps  (Paper claims: 9.3 ps)")

# ============================================================
# TEST 2: ABLATION — WITHOUT STATION IDs (TABLE 4)
# ============================================================
log("\n" + "=" * 70)
log("TEST 2: Ablation — Without Station IDs (Table 4 claims)")
log("=" * 70)

df_noID, feat_noID, cat_noID = build_features(df_raw, include_station_ids=False)
X_tr_n, X_te_n, y_tr_n, y_te_n = train_test_split(
    df_noID[feat_noID], df_noID["DelayResidual"], test_size=0.2, random_state=42
)

log("Training CatBoost (WITHOUT Station IDs)...")
model_noID = CatBoostRegressor(
    iterations=1000, learning_rate=0.05, depth=7,
    verbose=0, random_seed=42, cat_features=cat_noID
)
model_noID.fit(X_tr_n, y_tr_n)
preds_noID = model_noID.predict(X_te_n)
r2_noID = r2_score(y_te_n, preds_noID)
log(f"  Ablated R²: {r2_noID:.6f}   (Paper claims: 0.9363)")

# ============================================================
# TEST 3: LOSO — LEAVE ONE SESSION OUT (TABLE 2)
# ============================================================
log("\n" + "=" * 70)
log("TEST 3: Leave-One-Session-Out (Table 2 claims)")
log("=" * 70)

sessions = df["Session"].unique()
loso_results = []
for sess in sessions:
    mask_test = df["Session"] == sess
    mask_train = ~mask_test
    if mask_test.sum() < 10:
        continue
    m = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=7, verbose=0, random_seed=42, cat_features=cat_features)
    m.fit(df.loc[mask_train, features], df.loc[mask_train, "DelayResidual"])
    p = m.predict(df.loc[mask_test, features])
    r2 = r2_score(df.loc[mask_test, "DelayResidual"], p)
    rmse = np.sqrt(mean_squared_error(df.loc[mask_test, "DelayResidual"], p)) * 1e12
    loso_results.append({"Session": sess, "R2": r2, "RMSE_ps": rmse})

loso_df = pd.DataFrame(loso_results)
log(f"  Sessions tested: {len(loso_df)}")
log(f"  Global Mean R²: {loso_df['R2'].mean():.4f} ± {loso_df['R2'].std():.4f}   (Paper claims: 0.9291 ± 0.12)")
log(f"  Global Mean RMSE: {loso_df['RMSE_ps'].mean():.1f} ± {loso_df['RMSE_ps'].std():.1f} ps   (Paper claims: 148.0 ± 45.2)")
log(f"  Min R²: {loso_df['R2'].min():.4f}  (Session: {loso_df.loc[loso_df['R2'].idxmin(), 'Session']})")
log(f"  Max R²: {loso_df['R2'].max():.4f}")
loso_df.to_csv(os.path.join(OUT_DIR, "loso_results.csv"), index=False)

# ============================================================
# TEST 4: SEASONAL TRANSFER (TABLE 5)
# ============================================================
log("\n" + "=" * 70)
log("TEST 4: Seasonal Transfer Q1->Q2 (Table 5 claims)")
log("=" * 70)

df["Month"] = df["Session"].str[4:6].astype(int)
mask_q1 = df["Month"] <= 4
mask_q2 = df["Month"] > 4

m_season = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=7, verbose=0, random_seed=42, cat_features=cat_features)
m_season.fit(df.loc[mask_q1, features], df.loc[mask_q1, "DelayResidual"])
p_season = m_season.predict(df.loc[mask_q2, features])
r2_season = r2_score(df.loc[mask_q2, "DelayResidual"], p_season)
log(f"  Seasonal R²: {r2_season:.4f}   (Paper claims: 0.9113)")

# ============================================================
# TEST 5: LOCO — LEAVE ONE STATION OUT (TABLE 5)
# ============================================================
log("\n" + "=" * 70)
log("TEST 5: Leave-One-Station-Out / WESTFORD (Table 5 claims)")
log("=" * 70)

mask_west = (df["Station1"] == "WESTFORD") | (df["Station2"] == "WESTFORD")
m_loco = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=7, verbose=0, random_seed=42, cat_features=cat_features)
m_loco.fit(df.loc[~mask_west, features], df.loc[~mask_west, "DelayResidual"])
p_loco = m_loco.predict(df.loc[mask_west, features])
r2_loco = r2_score(df.loc[mask_west, "DelayResidual"], p_loco)
log(f"  LOCO R²: {r2_loco:.4f}   (Paper claims: 0.5665)")

# ============================================================
# TEST 6: BASELINE SCATTER REDUCTION (replaces old Table 3)
# ============================================================
log("\n" + "=" * 70)
log("TEST 6: Baseline Scatter Reduction (replaces Table 3)")
log("=" * 70)

df_test = df.loc[idx_test].copy()
df_test["Hybrid_Error"] = df_test["DelayResidual"] - model_full.predict(df_test[features])

baselines_all = df_test["Baseline"].unique()
scatter_results = []
for bl in baselines_all:
    bl_data = df_test[df_test["Baseline"] == bl]
    sessions_bl = bl_data["Session"].unique()
    if len(sessions_bl) < 3:
        continue
    phys_wrms = []
    hybrid_wrms = []
    for s in sessions_bl:
        sd = bl_data[bl_data["Session"] == s]
        if len(sd) < 5:
            continue
        phys_wrms.append(np.sqrt(np.mean(sd["DelayResidual"].values**2)))
        hybrid_wrms.append(np.sqrt(np.mean(sd["Hybrid_Error"].values**2)))
    if len(phys_wrms) < 3:
        continue
    pa, ha = np.array(phys_wrms)*1e12, np.array(hybrid_wrms)*1e12
    ps, hs = np.std(pa, ddof=1), np.std(ha, ddof=1)
    imp = (ps - hs) / ps * 100 if ps > 0 else 0
    t_stat, p_val = stats.ttest_rel(pa, ha)
    scatter_results.append({"Baseline": bl, "Sessions": len(phys_wrms),
        "Physics_Scatter_ps": ps, "Hybrid_Scatter_ps": hs,
        "Improvement_pct": imp, "p_value": p_val})

sr_df = pd.DataFrame(scatter_results).sort_values("Improvement_pct", ascending=False)
sr_df.to_csv(os.path.join(OUT_DIR, "scatter_results.csv"), index=False)

log(f"  Baselines with 3+ sessions: {len(sr_df)}")
log(f"  Network mean improvement: {sr_df['Improvement_pct'].mean():.2f}%")
log(f"  Network median improvement: {sr_df['Improvement_pct'].median():.2f}%")
log(f"  Range: {sr_df['Improvement_pct'].min():.2f}% - {sr_df['Improvement_pct'].max():.2f}%")
sig = sr_df[sr_df["p_value"] < 0.05]
log(f"  Significant (p<0.05): {len(sig)}/{len(sr_df)}")

# Print top baselines
log("\n  Top baselines:")
for _, row in sr_df.head(8).iterrows():
    log(f"    {row['Baseline']:30s}  Sessions={row['Sessions']:2.0f}  "
        f"Phys={row['Physics_Scatter_ps']:12.0f}ps  Hybrid={row['Hybrid_Scatter_ps']:12.0f}ps  "
        f"Imp={row['Improvement_pct']:6.1f}%  p={row['p_value']:.6f}")

# ============================================================
# TEST 7: SHAP FEATURE IMPORTANCE (Section 4.2)
# ============================================================
log("\n" + "=" * 70)
log("TEST 7: SHAP Feature Importance (Section 4.2 claims)")
log("=" * 70)

try:
    import shap
    explainer = shap.TreeExplainer(model_full)
    # Use a subsample for speed
    shap_sample = X_test.sample(n=min(5000, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(shap_sample)
    
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    total_shap = mean_abs_shap.sum()
    
    feature_names = features
    shap_pct = {f: v/total_shap*100 for f, v in zip(feature_names, mean_abs_shap)}
    
    # Group by category
    hw = sum(v for k, v in shap_pct.items() if k in ["Station1", "Station2"])
    pressure = sum(v for k, v in shap_pct.items() if "Pres" in k)
    geometry = sum(v for k, v in shap_pct.items() if "MF" in k and "Pres" not in k)
    mf_pres = sum(v for k, v in shap_pct.items() if "MF_Pres" in k)
    humidity = sum(v for k, v in shap_pct.items() if any(x in k for x in ["Hum", "Temp", "WetRef"]))
    dynamic = sum(v for k, v in shap_pct.items() if any(x in k for x in ["SNR", "Hour"]))
    
    log(f"  Hardware (Station IDs):  {hw:.1f}%   (Paper claims: 42.3%)")
    log(f"  Pressure features:       {pressure:.1f}%   (Paper claims: 24.8%)")
    log(f"  Geometry (MF):           {geometry:.1f}%   (Paper claims: 12.1%)")
    log(f"  MF*Pressure interaction: {mf_pres:.1f}%   (Paper claims: 10.5%)")
    log(f"  Humidity/Temp/WetRef:    {humidity:.1f}%   (Paper claims: 6.4%)")
    log(f"  Dynamic (SNR, Hour):     {dynamic:.1f}%   (Paper claims: 3.9%)")
except Exception as e:
    log(f"  SHAP test FAILED: {e}")

# ============================================================
# FINAL SUMMARY
# ============================================================
log("\n" + "=" * 70)
log("FINAL AUDIT SUMMARY")
log("=" * 70)

# Save full report
with open(os.path.join(OUT_DIR, "full_audit_report.txt"), "w") as f:
    f.write("\n".join(report))

log(f"\nFull report saved to {OUT_DIR}/full_audit_report.txt")
log("[AUDIT COMPLETE]")
