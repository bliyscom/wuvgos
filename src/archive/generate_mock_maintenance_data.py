import os
import pandas as pd
import numpy as np

def generate_mock_maintenance_data(output_dir="data/processed", num_samples=5000):
    """
    Generates a synthetic time-series dataset mimicking VGOS station telemetry 
    (e.g., from the cryogenic cooler and antenna control unit) to test 
    anomaly detection and predictive maintenance models.
    """
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)
    
    # 1. Time Series Generation
    # Simulate data collected every 10 minutes over ~34 days
    time_index = pd.date_range(start='2026-01-01', periods=num_samples, freq='10T')
    
    # 2. Simulate Normal Telemetry
    # Cryo temperature usually stable around 20K
    cryo_temp_k = np.random.normal(20.0, 0.5, num_samples)
    
    # Motor current depends slightly on time of day (thermal expansion, wind)
    hour_of_day = time_index.hour
    motor_current_a = 5.0 + 0.5 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.normal(0, 0.2, num_samples)
    
    # Vibration (RMS)
    vibration_rms = np.random.normal(1.2, 0.1, num_samples)
    
    # 3. Inject Anomalies & Degradation
    # We will simulate a gradual degradation of the cryo cooler starting at step 3000
    degradation_start = 3000
    
    labels = np.zeros(num_samples) # 0 = Normal, 1 = Anomaly
    rul = np.full(num_samples, np.nan) # Remaining Useful Life
    
    for i in range(degradation_start, num_samples):
        # Temp slowly rises
        cryo_temp_k[i] += (i - degradation_start) * 0.005 
        # Vibration increases as mechanical wear happens
        vibration_rms[i] += (i - degradation_start) * 0.002
        
        # Mark as anomaly if temp goes above 25K
        if cryo_temp_k[i] > 25.0:
            labels[i] = 1
            
        rul[i] = num_samples - i
    
    # Fill normal RUL (assume max life is distance from start to end of array)
    for i in range(degradation_start):
        rul[i] = num_samples - i
        
    # 4. Construct DataFrame
    df = pd.DataFrame({
        'timestamp': time_index,
        'cryo_temp_k': cryo_temp_k,
        'motor_current_a': motor_current_a,
        'vibration_rms': vibration_rms,
        'anomaly_label': labels,
        'remaining_useful_life': rul
    })
    
    output_path = os.path.join(output_dir, 'vgos_maintenance_mock.csv')
    df.to_csv(output_path, index=False)
    print(f"Mock maintenance dataset generated at: {output_path}")

if __name__ == "__main__":
    generate_mock_maintenance_data()
