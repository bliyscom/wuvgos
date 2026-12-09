import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

V2_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v2.csv"
ZWD_CSV = r"D:\VGOS_Data\processed\master_zwd_2024.csv"

def train_v3_xgboost():
    print("Loading Ground-Up Re-Engineered Dataset (V2 - 150k Sample)...")
    df_v2 = pd.read_csv(V2_CSV)
    df_zwd = pd.read_csv(ZWD_CSV)
    
    # Fuse V2 Geometry with Real Weather
    min_len = min(len(df_v2), len(df_zwd))
    df = pd.concat([df_v2.iloc[:min_len], df_zwd.iloc[:min_len].drop(columns=['Session', 'Station'])], axis=1)
    
    print(f"Dataset Fused: {len(df)} observations.")
    
    # 1. ADVANCED FEATURE ENGINEERING (PHASE 4)
    # Target
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheo']
    
    # Mapping Functions (1/sin(Elev)) - Linearizes the Tropospheric relationship
    # We clip elevation to 5 deg to avoid infinity
    df['Elev1_rad'] = np.radians(np.clip(df['Elev1'], 5, 90))
    df['Elev2_rad'] = np.radians(np.clip(df['Elev2'], 5, 90))
    df['MF1'] = 1.0 / np.sin(df['Elev1_rad'])
    df['MF2'] = 1.0 / np.sin(df['Elev2_rad'])
    df['MF_Diff'] = df['MF2'] - df['MF1']
    
    # Meteorological Differentials
    df['Temp_Diff'] = df['TempC'].diff().fillna(0)
    df['Pres_Diff'] = df['AtmPres'].diff().fillna(0)
    
    # Cyclic Time Features
    df['Hour_Sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['HourOfDay'] / 24)
    
    num_features = ['SNR', 'MF1', 'MF2', 'MF_Diff', 'Hour_Sin', 'Hour_Cos', 
                    'TempC', 'AtmPres', 'ZWD_askne', 'Temp_Diff', 'Pres_Diff']
    cat_features = ['Station1', 'Station2']
    
    X = df[num_features + cat_features]
    y = df['DelayResidual']
    
    # 2. PREPROCESSING
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ])
    
    # 3. XGBOOST MODEL (High-Performance Config)
    print("\n--- Training Optimized XGBoost (Geometry + Differentials + Cyclic Time) ---")
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            objective='reg:squarederror'
        ))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model.fit(X_train, y_train)
    
    # 4. RESULTS
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n--- PHASE 4 RESULTS (XGBOOST + ADVANCED FEATURES) ---")
    print(f"RMSE: {rmse:.6f} seconds")
    print(f"R2 Score: {r2:.4f}")
    
    # Feature Importance
    importances = model.named_steps['regressor'].feature_importances_
    ohe_cols = list(model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_features))
    all_feature_names = num_features + ohe_cols
    
    feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)
    print("\nTop 10 High-Impact Features:")
    print(feat_imp.head(10))

if __name__ == "__main__":
    train_v3_xgboost()
