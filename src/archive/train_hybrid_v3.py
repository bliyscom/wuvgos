import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# PATHS
MASTER_V3_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"

def train_hybrid_v3():
    print("--- Training Hybrid Tropospheric Calibration Model (V3) ---")
    if not os.path.exists(MASTER_V3_CSV):
        print(f"Error: {MASTER_V3_CSV} not found. Please run the V3 pipeline first.")
        return

    # 1. LOAD DATA
    df = pd.read_csv(MASTER_V3_CSV)
    print(f"Loaded {len(df)} high-fidelity observations.")

    # 2. FEATURE ENGINEERING (Based on Proposal Module 1)
    # Target: The residual error that the physics model missed
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheo']
    
    # Geometry: Mapping functions (linearize the elevation dependence)
    # Clipping elevation to 5 degrees to avoid singularity at the horizon
    df['Elev1_rad'] = np.radians(np.clip(df['Elev1'], 5, 90))
    df['Elev2_rad'] = np.radians(np.clip(df['Elev2'], 5, 90))
    df['MF1'] = 1.0 / np.sin(df['Elev1_rad'])
    df['MF2'] = 1.0 / np.sin(df['Elev2_rad'])
    df['MF_Diff'] = df['MF2'] - df['MF1']
    
    # Meteorology: Station-Specific Differentials
    df['Temp_Diff'] = df['Temp2'] - df['Temp1']
    df['Pres_Diff'] = df['Pres2'] - df['Pres1']
    df['Hum_Diff'] = df['Hum2'] - df['Hum1']
    
    # Cyclic Time Features (Diurnal variations)
    df['Hour_Sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['HourOfDay'] / 24)
    
    # Feature Selection
    num_features = [
        'SNR', 'MF1', 'MF2', 'MF_Diff', 
        'Temp1', 'Pres1', 'Hum1', 'Temp2', 'Pres2', 'Hum2',
        'Temp_Diff', 'Pres_Diff', 'Hum_Diff',
        'Hour_Sin', 'Hour_Cos'
    ]
    cat_features = ['Station1', 'Station2']
    
    X = df[num_features + cat_features]
    y = df['DelayResidual']
    
    # 3. PREPROCESSING
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ])
    
    # 4. XGBOOST PIPELINE
    print("Building XGBoost Pipeline (Optimized for Geodetic Residuals)...")
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=10,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            objective='reg:squarederror',
            tree_method='hist' # Faster training
        ))
    ])
    
    # 5. TRAIN/TEST SPLIT
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Model...")
    model.fit(X_train, y_train)
    
    # 6. EVALUATION
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print("V3 HYBRID MODEL RESULTS")
    print("="*40)
    print(f"RMSE: {rmse:.6f} seconds")
    print(f"MAE:  {mae:.6f} seconds")
    print(f"R2 Score: {r2:.4f}")
    print("="*40)
    
    # 7. FEATURE IMPORTANCE
    importances = model.named_steps['regressor'].feature_importances_
    ohe_cols = list(model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_features))
    all_feature_names = num_features + ohe_cols
    
    feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)
    print("\nTop 10 High-Impact Features for Tropospheric Correction:")
    print(feat_imp.head(10))

    # 8. HYBRID PREDICTION EXAMPLE
    # Final Delay = Physics + AI Correction
    test_indices = X_test.index[:5]
    print("\nSample Hybrid Predictions (Physics + AI):")
    for idx in test_indices:
        phys_delay = df.loc[idx, 'DelayTheo']
        ai_corr = model.predict(X.loc[[idx]])[0]
        final_delay = phys_delay + ai_corr
        actual = df.loc[idx, 'GroupDelay']
        print(f"  Obs {idx}: Phys={phys_delay:.6f}s | AI_Corr={ai_corr:.6f}s | Hybrid={final_delay:.6f}s | Actual={actual:.6f}s")

if __name__ == "__main__":
    train_hybrid_v3()
