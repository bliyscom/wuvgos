import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import joblib

def run_calibration_pipeline(data_path="data/processed/vgos_mock_dataset.csv", model_dir="models", fig_dir="figures"):
    """
    Trains an AI model to predict the residual tropospheric delay and 
    evaluates the hybrid modeling approach.
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # The target we want the AI to learn is the difference between observed and modeled delay
    df['target_residual'] = df['observed_delay_m'] - df['modeled_delay_m']
    
    # Features for the AI model
    features = ['elevation_deg', 'temperature_k', 'pressure_hpa', 'humidity_percent']
    X = df[features]
    y = df['target_residual']
    
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Gradient Boosting Regressor (AI Model)...")
    # Using Gradient Boosting as our AI component
    ai_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    ai_model.fit(X_train, y_train)
    
    # Save the model
    model_path = os.path.join(model_dir, 'gb_residual_model.pkl')
    joblib.dump(ai_model, model_path)
    print(f"Model saved to {model_path}")
    
    print("Evaluating Model...")
    y_pred = ai_model.predict(X_test)
    
    # Metrics
    rmse_baseline = np.sqrt(mean_squared_error(y_test, np.zeros_like(y_test))) # Baseline assumes 0 residual
    rmse_hybrid = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"--- Results ---")
    print(f"Baseline Physics Model RMSE (Uncorrected Residual): {rmse_baseline*1000:.2f} mm")
    print(f"Hybrid AI Model RMSE (Corrected Residual):          {rmse_hybrid*1000:.2f} mm")
    print(f"Improvement: {(rmse_baseline - rmse_hybrid)/rmse_baseline * 100:.2f}%")
    
    # Visualization
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test * 1000, y_pred * 1000, alpha=0.3, color='blue', label='Predictions')
    plt.plot([min(y_test)*1000, max(y_test)*1000], [min(y_test)*1000, max(y_test)*1000], 'r--', label='Perfect Prediction')
    plt.title('AI Prediction of Tropospheric Residuals')
    plt.xlabel('True Residual (mm)')
    plt.ylabel('Predicted Residual (mm)')
    plt.legend()
    plt.grid(True)
    
    fig_path = os.path.join(fig_dir, 'residual_predictions.png')
    plt.savefig(fig_path)
    print(f"Plot saved to {fig_path}")

if __name__ == "__main__":
    run_calibration_pipeline()
