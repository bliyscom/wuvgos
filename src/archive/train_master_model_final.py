import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

VGOS_CSV = r"D:\VGOS_Data\processed\master_vgos_2024.csv"
ZWD_CSV = r"D:\VGOS_Data\processed\master_zwd_2024.csv"

def train_final_real_model():
    print("Loading REAL VGOS and REAL ZWD/Meteo Datasets...")
    
    # Load VGOS Observations
    vgos_df = pd.read_csv(VGOS_CSV)
    # Load ZWD/Meteo Products (which the user pointed out were already in the folder)
    zwd_df = pd.read_csv(ZWD_CSV)
    
    # Concatenate columns (since they share the same row order and count: 442,899)
    # We drop duplicate 'Session' column from the second dataframe
    df = pd.concat([vgos_df, zwd_df.drop(columns=['Session'])], axis=1)
    
    print(f"Successfully fused {len(df)} real-world observation vectors!")
    
    # 1. INITIAL PREPROCESSING & CLEANING
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # TARGET: DelayResidual (GroupDelay - DelayTheoretical)
    # FEATURES: REAL Meteorological and ZWD variables
    features = ['SNR', 'TempC', 'RelHum', 'AtmPres', 'VaporPressure', 'SpecificHumidity', 'DewPoint', 'ZWD_askne']
    X = df[features]
    y = df['DelayResidual']
    
    # 2. OUTLIER FILTRATION (Isolation Forest)
    print("\n--- Applying Unsupervised Outlier Filtration (Preventing Data Leakage) ---")
    iso = IsolationForest(contamination=0.01, random_state=42)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Detect anomalies only on training data
    anomalies_train = iso.fit_predict(pd.concat([X_train_raw['SNR'], y_train_raw], axis=1))
    clean_mask = anomalies_train != -1
    
    X_train_clean = X_train_raw[clean_mask]
    y_train_clean = y_train_raw[clean_mask]
    print(f"Removed {len(X_train_raw) - len(X_train_clean)} severe anomalies from the training set.")
    
    # 3. STANDARDIZATION
    print("Applying StandardScaler to REAL features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # 4. OVERFITTING PREVENTION
    print("\n--- Training Final Gradient Boosting Regressor (Strict Constraints) ---")
    gbr = GradientBoostingRegressor(
        n_estimators=100, 
        learning_rate=0.1,
        max_depth=5,            
        min_samples_split=10,   
        subsample=0.8,          
        random_state=42
    )
    
    gbr.fit(X_train_scaled, y_train_clean)
    
    # 5. EVALUATION
    y_pred = gbr.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
    mae = mean_absolute_error(y_test_raw, y_pred)
    r2 = r2_score(y_test_raw, y_pred)
    
    print(f"\n--- EMPIRICAL RESULTS ON REAL 2024 VGOS+ZWD DATA ---")
    print(f"RMSE: {rmse:.6f} seconds")
    print(f"MAE:  {mae:.6f} seconds")
    print(f"R2 Score: {r2:.4f}")
    
    # 6. FEATURE IMPORTANCE (REAL Meteorological Impact)
    print("\n--- Real Feature Importance (SHAP Proxy) ---")
    importances = gbr.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    for i in sorted_idx:
        print(f"Feature '{features[i]}': {importances[i]*100:.2f}% contribution")

if __name__ == "__main__":
    train_final_real_model()
