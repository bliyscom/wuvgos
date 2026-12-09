"""
Rigorous Validation & Ablation Studies (Reviewer Revisions)
===========================================================
Addresses concerns regarding:
1. Leakage (R2=0.9997) via Temporal/Seasonal splits.
2. Generalization via Leave-One-Station-Out (LOCO).
3. Station ID dependency via Feature Ablation.

Author: Babey Dimla Tonny
"""

import os
import pandas as pd
import numpy as np
import catboost as cb
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt

MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
REPORT_DIR = "reports/rigorous_validation"
os.makedirs(REPORT_DIR, exist_ok=True)

def build_dataset(df: pd.DataFrame, include_station_ids=True):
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

    num_features = [
        "SNR", "MF1", "MF2", "MF_Diff", "MF_Mean", "MF1_sq", "MF2_sq",
        "Temp1", "Pres1", "Hum1", "Temp2", "Pres2", "Hum2",
        "MF_Pres1", "MF_Pres2", "WetRef1", "WetRef2", "Hour_Sin", "Hour_Cos"
    ]
    
    features = num_features.copy()
    cat_features = []
    
    if include_station_ids:
        cat_features = ["Station1", "Station2"]
        features += cat_features
        for col in cat_features:
            df[col] = df[col].astype(str)

    X = df[features]
    y = df["DelayResidual"]
    
    return X, y, df, cat_features

def run_experiment(X_train, y_train, X_test, y_test, cat_features, name):
    print(f"  Running Experiment: {name}")
    model = cb.CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=7,
        verbose=0,
        random_seed=42,
        cat_features=cat_features
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"    R2: {r2:.4f}, RMSE: {rmse*1e12:.2f} ps")
    return r2, rmse

def main():
    df_raw = pd.read_csv(MASTER_CSV)
    print(f"Loaded {len(df_raw)} observations.")

    # --- 1. ABLATION STUDY: Importance of Station IDs ---
    print("\n--- [A] Ablation: Influence of Station Identifiers ---")
    X_full, y_full, df_full, cat_full = build_dataset(df_raw, include_station_ids=True)
    X_no_id, y_no_id, _, cat_none = build_dataset(df_raw, include_station_ids=False)

    from sklearn.model_selection import train_test_split
    X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(X_full, y_full, test_size=0.2, random_state=42)
    X_tr_n, X_te_n, y_tr_n, y_te_n = train_test_split(X_no_id, y_no_id, test_size=0.2, random_state=42)

    r2_f, _ = run_experiment(X_tr_f, y_tr_f, X_te_f, y_te_f, cat_full, "With Station IDs")
    r2_n, _ = run_experiment(X_tr_n, y_tr_n, X_te_n, y_te_n, cat_none, "Without Station IDs")
    
    # --- 2. TEMPORAL LEAKAGE TEST: Seasonal Split ---
    print("\n--- [B] Temporal Generalization: Seasonal Transfer (Q1 -> Q2) ---")
    # Using 'Session' to split. Sessions start with YYYYMMDD
    df_full['Month'] = df_full['Session'].str[4:6].astype(int)
    mask_train = df_full['Month'] <= 4 # Jan - Apr
    mask_test = df_full['Month'] > 4  # May - Aug
    
    r2_season, _ = run_experiment(
        X_full[mask_train], y_full[mask_train], 
        X_full[mask_test], y_full[mask_test], 
        cat_full, "Seasonal Split (Train: Q1, Test: Q2)"
    )

    # --- 3. GEOGRAPHIC GENERALIZATION: Leave-One-Station-Out (LOCO) ---
    print("\n--- [C] Geographic Generalization: Leave-One-Station-Out (LOCO) ---")
    stations = pd.concat([df_full['Station1'], df_full['Station2']]).unique()
    loco_results = []
    
    # We test on WESTFORD specifically as a key benchmark station
    target_station = "WESTFORD"
    mask_test = (df_full['Station1'] == target_station) | (df_full['Station2'] == target_station)
    mask_train = ~mask_test
    
    r2_loco, _ = run_experiment(
        X_full[mask_train], y_full[mask_train],
        X_full[mask_test], y_full[mask_test],
        cat_full, f"LOCO: Train excluding {target_station}, Test on {target_station}"
    )

    # --- SUMMARY REPORT ---
    with open(os.path.join(REPORT_DIR, "validation_summary.txt"), "w") as f:
        f.write("RIGOROUS VALIDATION SUMMARY\n")
        f.write("===========================\n\n")
        f.write(f"1. Station ID Ablation:\n")
        f.write(f"   - With Station IDs:    R2 = {r2_f:.4f}\n")
        f.write(f"   - Without Station IDs: R2 = {r2_n:.4f}\n")
        f.write(f"   - Delta R2:           {r2_f - r2_n:.4f}\n\n")
        f.write(f"2. Seasonal Transfer (Q1 -> Q2):\n")
        f.write(f"   - R2 Score:           {r2_season:.4f}\n\n")
        f.write(f"3. Leave-One-Station-Out (WESTFORD):\n")
        f.write(f"   - R2 Score:           {r2_loco:.4f}\n")

    print(f"\n[DONE] Rigorous validation results saved to {REPORT_DIR}")

if __name__ == "__main__":
    main()
