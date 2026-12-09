"""
Validation of the Best Tropospheric Model (CatBoost)
=====================================================
Performs:
1. Leave-One-Session-Out (LOSO) Generalization Testing
2. SHAP Interpretability Analysis
3. Baseline Length Repeatability Simulation

Author: Babey Dimla Tonny
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import catboost as cb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
REPORT_DIR = "reports/figures"
MODEL_PATH = "models/vgos_catboost_best.cbm"

def build_features(df: pd.DataFrame) -> tuple:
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
    df["Temp_Diff"] = df["Temp2"] - df["Temp1"]
    df["Pres_Diff"] = df["Pres2"] - df["Pres1"]
    df["Hum_Diff"]  = df["Hum2"]  - df["Hum1"]
    df["MF_Pres1"] = df["MF1"] * df["Pres1"]
    df["MF_Pres2"] = df["MF2"] * df["Pres2"]
    df["WetRef1"] = df["Hum1"] / (df["Temp1"] + 273.15)
    df["WetRef2"] = df["Hum2"] / (df["Temp2"] + 273.15)
    df["Hour_Sin"] = np.sin(2 * np.pi * df["HourOfDay"] / 24)
    df["Hour_Cos"] = np.cos(2 * np.pi * df["HourOfDay"] / 24)

    num_features = [
        "SNR", "MF1", "MF2", "MF_Diff", "MF_Mean", "MF1_sq", "MF2_sq",
        "Temp1", "Pres1", "Hum1", "Temp2", "Pres2", "Hum2",
        "Temp_Diff", "Pres_Diff", "Hum_Diff", "MF_Pres1", "MF_Pres2",
        "WetRef1", "WetRef2", "Hour_Sin", "Hour_Cos"
    ]
    cat_features = ["Station1", "Station2"]
    
    # CatBoost expects string/category for cat_features
    for col in cat_features:
        df[col] = df[col].astype(str)

    X = df[num_features + cat_features]
    y = df["DelayResidual"]
    
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ]
    )
    X_processed = preprocessor.fit_transform(X)
    feature_names = num_features + list(preprocessor.named_transformers_["cat"].get_feature_names_out(cat_features))
    
    X_df = pd.DataFrame(X_processed, columns=feature_names, index=df.index)
    
    return X_df, y, df

def run_loso(df_full, X, y):
    print("\n--- 1. Leave-One-Session-Out (LOSO) Validation ---")
    sessions = df_full['Session'].unique()
    loso_results = []
    
    for sess in sessions:
        mask_test = df_full['Session'] == sess
        mask_train = ~mask_test
        
        X_train, y_train = X[mask_train], y[mask_train]
        X_test, y_test = X[mask_test], y[mask_test]
        
        if len(y_test) == 0 or len(y_train) == 0:
            continue
            
        model = cb.CatBoostRegressor(
            iterations=500, # reduced for faster LOSO
            learning_rate=0.05,
            depth=6,
            verbose=0,
            random_seed=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        loso_results.append({"Session": sess, "R2": r2, "RMSE (ps)": rmse * 1e12})
        print(f"  {sess} -> R2: {r2:.4f}, RMSE: {rmse*1e12:.1f} ps")
        
    res_df = pd.DataFrame(loso_results)
    avg_r2 = res_df["R2"].mean()
    print(f"\n[OK] Average LOSO R2: {avg_r2:.4f}")
    
    plt.figure(figsize=(10, 5))
    plt.bar(res_df['Session'], res_df['R2'], color='steelblue')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('R2 Score')
    plt.title('CatBoost Generalization Across Sessions (LOSO)')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'loso_catboost_generalization.png'))
    print("[OK] LOSO plot saved.")
    return avg_r2

def run_shap(model, X_test):
    print("\n--- 2. SHAP Interpretability Analysis ---")
    X_sample = X_test.sample(2000, random_state=42)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Feature Impact on Tropospheric Residuals (CatBoost)")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "shap_summary_catboost.png"))
    print("[OK] SHAP summary plot saved.")

def simulate_repeatability(model, df_full, X):
    print("\n--- 3. Baseline Length Repeatability Simulation ---")
    # Proxy: Assume length error is proportional to delay residual.
    # Compare original DelayResidual variance to (DelayResidual - PredictedResidual) variance
    preds = model.predict(X)
    df_full["AI_Correction"] = preds
    df_full["Corrected_Residual"] = df_full["DelayResidual"] - df_full["AI_Correction"]
    
    orig_rms = np.sqrt((df_full["DelayResidual"]**2).mean())
    new_rms = np.sqrt((df_full["Corrected_Residual"]**2).mean())
    
    improvement = ((orig_rms - new_rms) / orig_rms) * 100
    
    print(f"  Original Residual RMS : {orig_rms*1e12:.1f} ps")
    print(f"  AI-Corrected RMS      : {new_rms*1e12:.1f} ps")
    print(f"  Repeatability Improvement: {improvement:.2f}%")
    return improvement

def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    df = pd.read_csv(MASTER_CSV)
    X, y, df_full = build_features(df)
    
    print(f"Loaded {len(df_full)} observations.")
    
    if os.path.exists(MODEL_PATH):
        print("Loading existing best model...")
        model = cb.CatBoostRegressor()
        model.load_model(MODEL_PATH)
    else:
        print("Training model...")
        model = cb.CatBoostRegressor(iterations=2000, learning_rate=0.05, depth=8, verbose=0)
        model.fit(X, y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    run_shap(model, X_test)
    simulate_repeatability(model, df_full, X)
    run_loso(df_full, X, y)
    
if __name__ == "__main__":
    main()
