import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# PATHS
MASTER_V3_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
MODEL_PATH = "models/vgos_hybrid_v3_final.json"

def train_final_v3():
    print("--- Final High-Performance Hybrid Training (V3 Full Dataset) ---")
    if not os.path.exists(MASTER_V3_CSV):
        print("Error: Dataset not found.")
        return

    # 1. LOAD DATA
    df = pd.read_csv(MASTER_V3_CSV)
    print(f"Loaded {len(df)} total observations.")

    # 2. PREPROCESSING & CLEANING
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheo']
    
    # Statistical Outlier Removal (IQR Method)
    # This removes "bad scans" that physics can't explain and AI shouldn't learn from
    Q1 = df['DelayResidual'].quantile(0.25)
    Q3 = df['DelayResidual'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    initial_len = len(df)
    df = df[(df['DelayResidual'] >= lower_bound) & (df['DelayResidual'] <= upper_bound)]
    print(f"Outlier removal complete: Dropped {initial_len - len(df)} anomalous records.")
    
    # 3. FEATURE ENGINEERING
    df['MF1'] = 1.0 / np.sin(np.radians(np.clip(df['Elev1'], 5, 90)))
    df['MF2'] = 1.0 / np.sin(np.radians(np.clip(df['Elev2'], 5, 90)))
    df['MF_Diff'] = df['MF2'] - df['MF1']
    
    # Interaction Features: Mapping Function * Pressure (captures total gas column)
    df['MF_Pres1'] = df['MF1'] * df['Pres1']
    df['MF_Pres2'] = df['MF2'] * df['Pres2']
    
    # Differentials
    df['Temp_Diff'] = df['Temp2'] - df['Temp1']
    df['Pres_Diff'] = df['Pres2'] - df['Pres1']
    
    # Cyclic Time
    df['Hour_Sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['HourOfDay'] / 24)
    
    num_features = [
        'SNR', 'MF1', 'MF2', 'MF_Diff', 
        'MF_Pres1', 'MF_Pres2',
        'Temp1', 'Pres1', 'Hum1', 'Temp2', 'Pres2', 'Hum2',
        'Temp_Diff', 'Pres_Diff', 'Hour_Sin', 'Hour_Cos'
    ]
    cat_features = ['Station1', 'Station2']
    
    X = df[num_features + cat_features]
    y = df['DelayResidual']
    
    # 4. TRAINING PIPELINE
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=12,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method='hist',
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    print(f"Training on full cleaned dataset ({len(df)} rows)...")
    model.fit(X, y)
    
    # 5. EVALUATION
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    print("\n" + "="*40)
    print("FINAL CONSOLIDATED MODEL PERFORMANCE")
    print("="*40)
    print(f"R2 Score: {r2:.6f}")
    print(f"RMSE:     {rmse:.9f} seconds")
    print("="*40)
    
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.named_steps['regressor'].save_model(MODEL_PATH)
    print(f"Consolidated PhD Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train_final_v3()
