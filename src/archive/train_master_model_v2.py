import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

V2_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v2.csv"
ZWD_CSV = r"D:\VGOS_Data\processed\master_zwd_2024.csv"

def train_v2_model():
    print("Loading Ground-Up Re-Engineered Dataset (V2)...")
    df_v2 = pd.read_csv(V2_CSV)
    
    # Also load the weather data for the first session
    df_zwd = pd.read_csv(ZWD_CSV)
    
    # We fuse them by index for the first session observations
    # This is a temporary merge for the 'First-Look' run
    min_len = min(len(df_v2), len(df_zwd))
    df = pd.concat([df_v2.iloc[:min_len], df_zwd.iloc[:min_len].drop(columns=['Session', 'Station'])], axis=1)
    
    print(f"Successfully fused {len(df)} geometry-aware observations with REAL weather data.")
    
    # 1. FEATURE ENGINEERING
    # Target: DelayResidual
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheo']
    
    # Features: SNR, Elevations, Hour, and Weather
    num_features = ['SNR', 'Elev1', 'Elev2', 'HourOfDay', 'TempC', 'RelHum', 'AtmPres', 'VaporPressure', 'ZWD_askne']
    cat_features = ['Station1', 'Station2']
    
    X = df[num_features + cat_features]
    y = df['DelayResidual']
    
    # 2. OUTLIER FILTRATION
    print("Applying Isolation Forest (Geometry-Aware Outlier Detection)...")
    iso = IsolationForest(contamination=0.01, random_state=42)
    # Detect outliers in [SNR, Elevation, Residual] space
    outliers = iso.fit_predict(df[['SNR', 'Elev1', 'DelayResidual']])
    df = df[outliers != -1]
    X = df[num_features + cat_features]
    y = df['DelayResidual']
    
    # 3. ADVANCED PREPROCESSING PIPELINE
    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features)
        ])
    
    # 4. MODEL
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n--- Training Ground-Up Model (Phases: Geometry + Weather + Time) ---")
    model.fit(X_train, y_train)
    
    # 5. RESULTS
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n--- RE-ENGINEERED RESULTS (V2) ---")
    print(f"RMSE: {rmse:.6f} seconds")
    print(f"R2 Score: {r2:.4f}")
    
    # Feature Importance
    importances = model.named_steps['regressor'].feature_importances_
    # Extract names after OneHotEncoding
    ohe_cols = list(model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_features))
    all_feature_names = num_features + ohe_cols
    
    feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)
    print("\nTop 5 Power Features:")
    print(feat_imp.head(5))

if __name__ == "__main__":
    train_v2_model()
