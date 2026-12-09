import os
import pandas as pd
import numpy as np
import xgboost as xgb
import json
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# PATHS
MASTER_V3_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
COORDS_JSON = "data/processed/station_coords.json"

def calculate_repeatability():
    print("--- Baseline Length Repeatability (BLR) Validation ---")
    if not os.path.exists(MASTER_V3_CSV) or not os.path.exists(COORDS_JSON):
        print("Error: Required files missing.")
        return

    # 1. LOAD DATA
    df = pd.read_csv(MASTER_V3_CSV)
    with open(COORDS_JSON, 'r') as f:
        coords = json.load(f)

    # 2. FEATURE ENGINEERING
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheo']
    df['MF1'] = 1.0 / np.sin(np.radians(np.clip(df['Elev1'], 5, 90)))
    df['MF2'] = 1.0 / np.sin(np.radians(np.clip(df['Elev2'], 5, 90)))
    df['MF_Diff'] = df['MF2'] - df['MF1']
    df['Hour_Sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['HourOfDay'] / 24)
    
    num_features = ['SNR', 'MF1', 'MF2', 'MF_Diff', 'Temp1', 'Pres1', 'Hum1', 'Temp2', 'Pres2', 'Hum2', 'Hour_Sin', 'Hour_Cos']
    cat_features = ['Station1', 'Station2']
    
    # 3. TRAIN AI MODEL (Master Model)
    print("Training AI Model on all available data...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=8, random_state=42))
    ])
    
    X = df[num_features + cat_features]
    y = df['DelayResidual']
    model.fit(X, y)
    
    # 4. PREDICT AND CORRECT
    df['AI_Correction'] = model.predict(X)
    df['FinalResidual'] = df['DelayResidual'] - df['AI_Correction']
    
    # 5. CALCULATE REPEATABILITY PER BASELINE
    # A baseline is defined by the pair of stations (alphabetical to avoid directionality)
    df['Baseline'] = df.apply(lambda row: "-".join(sorted([row['Station1'], row['Station2']])), axis=1)
    
    # We want to see how much the residuals vary ACROSS SESSIONS for the same baseline
    # Initial Repeatability (Physics Only)
    physics_means = df.groupby(['Baseline', 'Session'])['DelayResidual'].mean()
    physics_rep = physics_means.groupby('Baseline').std()
    
    # Hybrid Repeatability (Physics + AI)
    hybrid_means = df.groupby(['Baseline', 'Session'])['FinalResidual'].mean()
    hybrid_rep = hybrid_means.groupby('Baseline').std()
    
    # Count sessions per baseline for filtering
    session_counts = physics_means.groupby('Baseline').count()
    
    results = pd.DataFrame({
        'Physics_STD_s': physics_rep,
        'Hybrid_STD_s': hybrid_rep,
        'Sessions': session_counts
    }).dropna()
    
    # Filter for robustness: only baselines appearing in at least 3 sessions
    results = results[results['Sessions'] >= 3]
    
    # Convert to millimeters (1s = 299,792,458,000 mm)
    C = 299792458 * 1000 
    results['Improvement_mm'] = (results['Physics_STD_s'] - results['Hybrid_STD_s']) * C
    results['Improvement_Pct'] = (1 - results['Hybrid_STD_s'] / results['Physics_STD_s']) * 100
    
    print("\n" + "="*60)
    print("BASELINE LENGTH REPEATABILITY RESULTS (Filtered: 3+ Sessions)")
    print("="*60)
    print(results.sort_values('Improvement_Pct', ascending=False))
    
    # Weighted average based on number of sessions
    avg_imp = results['Improvement_Pct'].mean()
    avg_mm = results['Improvement_mm'].mean()
    
    print("\nSUMMARY:")
    print(f"  Total Valid Baselines: {len(results)}")
    print(f"  Average Repeatability Improvement: {avg_imp:.2f}%")
    print(f"  Average Noise Reduction: {avg_mm:.2f} mm")
    print("="*60)

if __name__ == "__main__":
    calculate_repeatability()
