"""
Reproducibility Audit: Baseline Length Repeatability
=====================================================
This script tests whether the 33% improvement claim is reproducible.

CRITICAL: "Baseline length repeatability" requires computing the STANDARD 
DEVIATION of baseline lengths across sessions. But we do NOT have a geodetic
solver (VieVS, c5++). We only have delay residuals.

What we CAN compute: the session-level WRMS (weighted RMS) of delay residuals 
per baseline, and then the std dev of those WRMS values across sessions.
This is a proxy for repeatability.

Author: Babey Dimla Tonny
Audit Date: 2026-05-11
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"

def build_features(df):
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
    return df

print("=" * 70)
print("REPRODUCIBILITY AUDIT: Baseline Repeatability Claims")
print("=" * 70)

print("\nLoading data...")
df_raw = pd.read_csv(MASTER_CSV)
df = build_features(df_raw)
print(f"Total observations after cleaning: {len(df)}")

# --- STEP 1: Train CatBoost on full dataset (80/20 split) ---
num_features = [
    "SNR", "MF1", "MF2", "MF_Diff", "MF_Mean", "MF1_sq", "MF2_sq",
    "Temp1", "Pres1", "Hum1", "Temp2", "Pres2", "Hum2",
    "MF_Pres1", "MF_Pres2", "WetRef1", "WetRef2", "Hour_Sin", "Hour_Cos"
]
cat_features = ["Station1", "Station2"]
features = num_features + cat_features

for col in cat_features:
    df[col] = df[col].astype(str)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    df[features], df["DelayResidual"], df.index, test_size=0.2, random_state=42
)

print("\nTraining CatBoost model...")
model = CatBoostRegressor(
    iterations=1000, learning_rate=0.05, depth=7,
    verbose=200, random_seed=42, cat_features=cat_features
)
model.fit(X_train, y_train)

# Get predictions on TEST set only
preds_test = model.predict(X_test)
r2_test = r2_score(y_test, preds_test)
print(f"\nHold-out Test R²: {r2_test:.6f}")

# --- STEP 2: Compute per-session, per-baseline WRMS ---
df_test = df.loc[idx_test].copy()
df_test["AI_Residual"] = preds_test
df_test["Physics_Error"] = df_test["DelayResidual"]  # raw residual = physics error
df_test["Hybrid_Error"] = df_test["DelayResidual"] - df_test["AI_Residual"]  # what's left after AI

print("\n" + "=" * 70)
print("BASELINE REPEATABILITY ANALYSIS")
print("=" * 70)

# For each baseline, compute the WRMS of residuals per session, 
# then the std dev of session-level WRMS = "repeatability"
target_baselines = [
    "RAEGSMAR-WESTFORD",
    "ISHIOKA-WESTFORD",
    "ONSA13NE-WESTFORD",
    "KOKEE12M-WESTFORD"
]

results = []
for bl in target_baselines:
    mask = df_test["Baseline"] == bl
    df_bl = df_test[mask].copy()
    
    if len(df_bl) == 0:
        # Try reversed
        parts = bl.split("-")
        bl_rev = parts[1] + "-" + parts[0]
        mask = df_test["Baseline"] == bl_rev
        df_bl = df_test[mask].copy()
        if len(df_bl) == 0:
            print(f"\n  {bl}: NO DATA FOUND")
            continue
    
    sessions = df_bl["Session"].unique()
    
    physics_wrms_list = []
    hybrid_wrms_list = []
    
    for sess in sessions:
        df_sess = df_bl[df_bl["Session"] == sess]
        if len(df_sess) < 5:  # Need minimum observations
            continue
        
        physics_wrms = np.sqrt(np.mean(df_sess["Physics_Error"].values ** 2))
        hybrid_wrms = np.sqrt(np.mean(df_sess["Hybrid_Error"].values ** 2))
        
        physics_wrms_list.append(physics_wrms)
        hybrid_wrms_list.append(hybrid_wrms)
    
    if len(physics_wrms_list) < 3:
        print(f"\n  {bl}: Too few sessions ({len(physics_wrms_list)})")
        continue
    
    physics_wrms_arr = np.array(physics_wrms_list) * 1e12  # Convert to ps
    hybrid_wrms_arr = np.array(hybrid_wrms_list) * 1e12
    
    # Repeatability = std dev of per-session WRMS
    phys_repeat = np.std(physics_wrms_arr, ddof=1)
    hybrid_repeat = np.std(hybrid_wrms_arr, ddof=1)
    
    # Improvement
    improvement = (phys_repeat - hybrid_repeat) / phys_repeat * 100
    
    # Statistical significance: paired t-test on session WRMS values
    t_stat, p_value = stats.ttest_rel(physics_wrms_arr, hybrid_wrms_arr)
    
    # Wilcoxon signed-rank (non-parametric)
    try:
        w_stat, w_pvalue = stats.wilcoxon(physics_wrms_arr, hybrid_wrms_arr)
    except:
        w_pvalue = np.nan
    
    # Bootstrap 95% CI for improvement
    n_boot = 10000
    boot_improvements = []
    for _ in range(n_boot):
        idx = np.random.choice(len(physics_wrms_arr), size=len(physics_wrms_arr), replace=True)
        boot_phys = np.std(physics_wrms_arr[idx], ddof=1)
        boot_hybrid = np.std(hybrid_wrms_arr[idx], ddof=1)
        if boot_phys > 0:
            boot_improvements.append((boot_phys - boot_hybrid) / boot_phys * 100)
    ci_lower = np.percentile(boot_improvements, 2.5)
    ci_upper = np.percentile(boot_improvements, 97.5)
    
    results.append({
        'baseline': bl,
        'n_sessions': len(physics_wrms_list),
        'physics_repeat_ps': phys_repeat,
        'hybrid_repeat_ps': hybrid_repeat,
        'improvement_pct': improvement,
        'paired_t_pvalue': p_value,
        'wilcoxon_pvalue': w_pvalue,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    })
    
    print(f"\n  {bl}:")
    print(f"    Sessions: {len(physics_wrms_list)}")
    print(f"    Physics Repeatability (std of WRMS): {phys_repeat:.2f} ps")
    print(f"    Hybrid  Repeatability (std of WRMS): {hybrid_repeat:.2f} ps")
    print(f"    Improvement: {improvement:.2f}%")
    print(f"    95% CI: [{ci_lower:.1f}%, {ci_upper:.1f}%]")
    print(f"    Paired t-test p-value: {p_value:.6f}")
    print(f"    Wilcoxon p-value: {w_pvalue:.6f}")

# --- GLOBAL SUMMARY ---
print("\n" + "=" * 70)
print("GLOBAL SUMMARY")
print("=" * 70)

if results:
    improvements = [r['improvement_pct'] for r in results]
    print(f"  Number of baselines tested: {len(results)}")
    print(f"  Mean improvement: {np.mean(improvements):.2f}%")
    print(f"  Range: {np.min(improvements):.2f}% - {np.max(improvements):.2f}%")
    print(f"  Median: {np.median(improvements):.2f}%")
    
    sig_count = sum(1 for r in results if r['paired_t_pvalue'] < 0.05)
    print(f"  Statistically significant (p<0.05): {sig_count}/{len(results)}")
else:
    print("  No baseline results computed!")

print("\n[AUDIT COMPLETE]")
