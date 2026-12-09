import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

def run_maintenance_pipeline(data_path="data/processed/vgos_maintenance_mock.csv", model_dir="models", fig_dir="figures"):
    """
    Trains an Isolation Forest anomaly detection model to identify 
    equipment degradation in VGOS station telemetry.
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    
    print("Loading telemetry data...")
    df = pd.read_csv(data_path, parse_dates=['timestamp'])
    
    # Feature Selection for Anomaly Detection
    features = ['cryo_temp_k', 'motor_current_a', 'vibration_rms']
    X = df[features]
    
    # In practice, Isolation Forest is trained on 'normal' data if available,
    # or the entire dataset if we assume anomalies are a small fraction.
    # Here we train on the first 2500 samples which are purely normal.
    print("Training Isolation Forest...")
    X_train_normal = X.iloc[:2500]
    
    iso_forest = IsolationForest(contamination=0.01, random_state=42)
    iso_forest.fit(X_train_normal)
    
    # Save the model
    model_path = os.path.join(model_dir, 'iso_forest_model.pkl')
    joblib.dump(iso_forest, model_path)
    print(f"Model saved to {model_path}")
    
    print("Evaluating Model on Full Timeline...")
    # Predict on the entire dataset: 1 for normal, -1 for anomaly
    predictions = iso_forest.predict(X)
    
    # Convert predictions to 0 (normal) and 1 (anomaly) to match our labels
    df['predicted_anomaly'] = np.where(predictions == -1, 1, 0)
    
    # Evaluation Metrics
    print("\n--- Classification Report ---")
    print(classification_report(df['anomaly_label'], df['predicted_anomaly'], target_names=['Normal', 'Anomaly']))
    
    # Visualization
    plt.figure(figsize=(12, 6))
    
    # Plot Cryo Temp
    plt.plot(df['timestamp'], df['cryo_temp_k'], label='Cryo Temperature (K)', color='blue', alpha=0.6)
    
    # Highlight true anomalies
    anomalies = df[df['anomaly_label'] == 1]
    plt.scatter(anomalies['timestamp'], anomalies['cryo_temp_k'], color='red', s=10, label='True Anomalies')
    
    # Highlight predicted anomalies
    pred_anomalies = df[df['predicted_anomaly'] == 1]
    plt.scatter(pred_anomalies['timestamp'], pred_anomalies['cryo_temp_k'], color='orange', marker='x', s=30, label='Predicted Anomalies')
    
    plt.axvline(x=df['timestamp'].iloc[3000], color='gray', linestyle='--', label='Degradation Start')
    
    plt.title('Predictive Maintenance: Cryogenic Cooler Degradation Detection')
    plt.xlabel('Time')
    plt.ylabel('Temperature (K)')
    plt.legend()
    plt.grid(True)
    
    fig_path = os.path.join(fig_dir, 'maintenance_anomalies.png')
    plt.savefig(fig_path)
    print(f"\nPlot saved to {fig_path}")

if __name__ == "__main__":
    run_maintenance_pipeline()
