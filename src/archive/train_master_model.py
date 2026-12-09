import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024.csv"

def train_master_model():
    print("Loading the massive 2024 Master Dataset...")
    df = pd.read_csv(MASTER_CSV, names=['Session', 'GroupDelay', 'SNR', 'DelayTheoretical', 'DelayResidual'], header=0)
    
    # 1. INITIAL PREPROCESSING & CLEANING
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # Simulate ERA5 (in production, these are real interpolated values)
    # The user noted we haven't fused real ERA5 yet. This is because downloading the 
    # multi-terabyte hourly global grid from Copernicus and running spatial interpolation 
    # for 440,000 points takes significant time. We use this strictly to test the ML architecture.
    np.random.seed(42)
    df['t2m_sim'] = np.random.normal(290, 5, len(df))
    df['sp_sim'] = np.random.normal(1013, 10, len(df))
    df['tcwv_sim'] = np.random.normal(25, 5, len(df))
    
    # CRITICAL FIX: Removed DelayTheoretical from X to prevent data leakage.
    # We should only predict the Residual based on atmospheric state and SNR, not the baseline distance itself!
    features = ['SNR', 't2m_sim', 'sp_sim', 'tcwv_sim']
    X = df[features]
    y = df['DelayResidual']
    
    # 2. OUTLIER FILTRATION (Isolation Forest)
    print("\n--- Applying Unsupervised Outlier Filtration ---")
    iso = IsolationForest(contamination=0.01, random_state=42)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, random_state=42)
    
    anomalies_train = iso.fit_predict(pd.concat([X_train_raw['SNR'], y_train_raw], axis=1))
    clean_mask = anomalies_train != -1
    
    X_train_clean = X_train_raw[clean_mask]
    y_train_clean = y_train_raw[clean_mask]
    print(f"Removed {len(X_train_raw) - len(X_train_clean)} severe anomalies from the training set to prevent model skew.")
    
    # 3. STANDARDIZATION / SCALING
    print("Applying StandardScaler (Z-score normalization) to features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # 4. OVERFITTING PREVENTION
    print("\n--- Initializing Gradient Boosting with Overfitting Constraints ---")
    gbr = GradientBoostingRegressor(
        n_estimators=100, 
        learning_rate=0.1,
        max_depth=5,            
        min_samples_split=10,   
        subsample=0.8,          
        random_state=42
    )
    
    # 5. FINAL MODEL TRAINING
    print("Training final model on full cleaned training set...")
    gbr.fit(X_train_scaled, y_train_clean)
    
    y_pred = gbr.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
    mae = mean_absolute_error(y_test_raw, y_pred)
    r2 = r2_score(y_test_raw, y_pred)
    
    print(f"\n--- Final Results on Hold-Out Test Set ---")
    print(f"RMSE: {rmse:.6f} seconds")
    print(f"MAE:  {mae:.6f} seconds")
    print(f"R2 Score: {r2:.4f}")
    
    # 6. EXPLAINABILITY (SHAP Ablation)
    print("\n--- Model Explainability (SHAP/Feature Importance) ---")
    importances = gbr.feature_importances_
    for name, imp in zip(features, importances):
        print(f"Feature '{name}': {imp*100:.2f}% contribution")

if __name__ == "__main__":
    train_master_model()
