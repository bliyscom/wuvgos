import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Define paths
DATA_PATH = r"D:\VGOS_Data\processed\master_maintenance_timeseries.csv"
RESULTS_DIR = r"D:\VGOS_Data\processed\results"
PLOT_PATH = os.path.join(RESULTS_DIR, "maintenance_anomalies.png")

def main():
    print("Loading predictive maintenance data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return
        
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows.")
    
    # Ensure results directory exists
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Sort by Session, Station, Time to ensure sequential data
    df = df.sort_values(by=['Station', 'Session', 'Time_s'])
    
    print("Engineering rolling features...")
    # Calculate rolling standard deviation (jitter) and rolling mean
    # Group by Station and Session so we don't roll across different sessions
    df['Cable_Delay_s_rolling_std'] = df.groupby(['Station', 'Session'])['Cable_Delay_s'].transform(lambda x: x.rolling(window=10, min_periods=1).std())
    df['Cable_Delay_s_rolling_mean'] = df.groupby(['Station', 'Session'])['Cable_Delay_s'].transform(lambda x: x.rolling(window=10, min_periods=1).mean())
    df['Temp_diff'] = df.groupby(['Station', 'Session'])['TempC'].transform(lambda x: x.diff())
    
    # Fill any NaNs created by rolling/diff with 0 or mean
    df['Cable_Delay_s_rolling_std'] = df['Cable_Delay_s_rolling_std'].fillna(0)
    df['Temp_diff'] = df['Temp_diff'].fillna(0)
    
    # Select features for the model
    features = ['Cable_Delay_s', 'Cable_Delay_s_rolling_std', 'TempC', 'Temp_diff']
    
    # Impute missing values (e.g. if some sessions lack temperature)
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(df[features])
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    print("Training Isolation Forest anomaly detection model...")
    # Train Isolation Forest
    # contamination parameter determines the expected proportion of outliers
    iso_forest = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    df['Anomaly'] = iso_forest.fit_predict(X_scaled)
    
    # In IsolationForest, -1 indicates an anomaly and 1 indicates normal
    anomalies = df[df['Anomaly'] == -1]
    print(f"Detected {len(anomalies)} anomalous records (potential hardware precursors).")
    
    # Let's visualize anomalies for one station with the most data
    # Find station with most records
    top_station = df['Station'].value_counts().idxmax()
    print(f"Generating visualization for station: {top_station}...")
    
    df_station = df[df['Station'] == top_station].copy()
    # Reset index for plotting continuous time series
    df_station = df_station.reset_index(drop=True)
    
    plt.figure(figsize=(15, 8))
    
    # Plot Cable Delay
    plt.plot(df_station.index, df_station['Cable_Delay_s'], label='Cable Delay', color='blue', alpha=0.6)
    
    # Highlight anomalies
    station_anomalies = df_station[df_station['Anomaly'] == -1]
    plt.scatter(station_anomalies.index, station_anomalies['Cable_Delay_s'], color='red', label='Detected Anomaly', zorder=5)
    
    plt.title(f"Predictive Maintenance: Hardware Anomalies at {top_station}")
    plt.xlabel("Observation Index (Time)")
    plt.ylabel("Cable Delay (s)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    print(f"Saved anomaly visualization to {PLOT_PATH}")
    
    # Summarize anomalies by station
    anomaly_summary = df[df['Anomaly'] == -1].groupby('Station').size().reset_index(name='Anomaly_Count')
    print("\nAnomalies per Station:")
    print(anomaly_summary.sort_values(by='Anomaly_Count', ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()
