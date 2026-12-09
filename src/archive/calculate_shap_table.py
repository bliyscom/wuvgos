import xgboost as xgb
import pandas as pd
import numpy as np
import shap
import os

def calculate_shap_percentages():
    MODEL_PATH = "models/vgos_hybrid_v3_final.json"
    DATA_PATH = "D:/VGOS_data/processed/master_vgos_2024_v3.csv"
    
    if not os.path.exists(MODEL_PATH): return
    
    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)
    
    # Load a sample for SHAP
    df = pd.read_csv(DATA_PATH, nrows=5000)
    
    # Reconstruct features (same as training)
    df['Elev1_rad'] = np.radians(np.clip(df['Elev1'], 5, 90))
    df['Elev2_rad'] = np.radians(np.clip(df['Elev2'], 5, 90))
    df['MF1'] = 1.0 / np.sin(df['Elev1_rad'])
    df['MF2'] = 1.0 / np.sin(df['Elev2_rad'])
    df['MF_Diff'] = df['MF2'] - df['MF1']
    df['MF_Pres1'] = df['MF1'] * df['Pres1']
    df['MF_Pres2'] = df['MF2'] * df['Pres2']
    df['Temp_Diff'] = df['Temp2'] - df['Temp1']
    df['Pres_Diff'] = df['Pres2'] - df['Pres1']
    df['Hour_Sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['HourOfDay'] / 24)
    
    num_features = ['SNR', 'MF1', 'MF2', 'MF_Diff', 'MF_Pres1', 'MF_Pres2', 'Temp1', 'Pres1', 'Hum1', 'Temp2', 'Pres2', 'Hum2', 'Temp_Diff', 'Pres_Diff', 'Hour_Sin', 'Hour_Cos']
    X = df[num_features] # Ignoring categories for simplicity in this quick calc
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Calculate Mean Absolute SHAP
    mean_shap = np.abs(shap_values).mean(axis=0)
    total_shap = mean_shap.sum()
    percentages = (mean_shap / total_shap) * 100
    
    results = pd.DataFrame({'Feature': num_features, 'Influence_%': percentages})
    print(results.sort_values('Influence_%', ascending=False))

if __name__ == "__main__":
    calculate_shap_percentages()
