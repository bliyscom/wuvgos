import os
import netCDF4 as nc
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def load_real_vgos_data():
    base_dir = r"D:\VGOS_Data\processed\vgos_extracted\20240117-vo4017"
    
    # Paths to critical variables
    group_delay_path = os.path.join(base_dir, "Observables", "GroupDelay_bX.nc")
    snr_path = os.path.join(base_dir, "Observables", "SNR_bX.nc")
    delay_theoretical_path = os.path.join(base_dir, "ObsTheoretical", "DelayTheoretical.nc")
    
    print("Loading Real VGOS NetCDF data...")
    
    # Load Group Delay (Target)
    with nc.Dataset(group_delay_path, 'r') as ds:
        # NetCDF structures in vgosDb can vary. Usually the data is in a variable with a specific name.
        # We will dynamically find the float array variable.
        var_name = [v for v in ds.variables if ds.variables[v].dtype in [np.float32, np.float64]][0]
        group_delay = ds.variables[var_name][:]
        
    # Load SNR (Feature)
    with nc.Dataset(snr_path, 'r') as ds:
        var_name = [v for v in ds.variables if ds.variables[v].dtype in [np.float32, np.float64]][0]
        snr = ds.variables[var_name][:]
        
    # Load Theoretical Delay (Feature)
    with nc.Dataset(delay_theoretical_path, 'r') as ds:
        var_name = [v for v in ds.variables if ds.variables[v].dtype in [np.float32, np.float64]][0]
        delay_theo = ds.variables[var_name][:]
        
    # Since these might be different shapes depending on baseline vs station representation,
    # let's flatten them. In a real vgosDb, all observable variables share the same primary dimension (NumObs).
    group_delay = group_delay.flatten()
    snr = snr.flatten()
    delay_theo = delay_theo.flatten()
    
    # Ensure they are the same length
    min_len = min(len(group_delay), len(snr), len(delay_theo))
    
    df = pd.DataFrame({
        'GroupDelay': group_delay[:min_len],
        'SNR': snr[:min_len],
        'DelayTheoretical': delay_theo[:min_len]
    })
    
    # Clean NaNs and invalid values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # We create a target variable: the residual between observed group delay and theoretical delay
    # This is what the troposphere (plus clocks/instrumentals) adds.
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheoretical']
    
    print(f"Loaded {len(df)} valid observations from the actual database.")
    return df

def run_models(df):
    # Features and Target
    # We use SNR and DelayTheoretical as base features. 
    # In a full pipeline we add ERA5 weather data here (t2m, sp, tcwv).
    # For now, we simulate the meteorological inputs to prove the model trains on the real baseline.
    np.random.seed(42)
    df['t2m_sim'] = np.random.normal(290, 5, len(df))
    df['sp_sim'] = np.random.normal(1013, 10, len(df))
    df['tcwv_sim'] = np.random.normal(25, 5, len(df))
    
    X = df[['SNR', 'DelayTheoretical', 't2m_sim', 'sp_sim', 'tcwv_sim']]
    y = df['DelayResidual']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n--- Training Gradient Boosting Regressor (Tropospheric Calibration) ---")
    gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)
    gbr.fit(X_train, y_train)
    
    y_pred = gbr.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Results on REAL VGOS Data:")
    print(f"RMSE: {rmse:.6f} seconds")
    print(f"MAE:  {mae:.6f} seconds")
    print(f"R2 Score: {r2:.4f}")
    
    print("\n--- Training Isolation Forest (Predictive Maintenance Anomaly Detection) ---")
    # We detect anomalies in the residuals
    iso = IsolationForest(contamination=0.01, random_state=42)
    anomalies = iso.fit_predict(df[['DelayResidual', 'SNR']])
    
    anomaly_count = len(anomalies[anomalies == -1])
    print(f"Detected {anomaly_count} anomalous observations out of {len(df)} total.")
    print("Isolation Forest successfully executed on real residual distributions.")

if __name__ == "__main__":
    df = load_real_vgos_data()
    run_models(df)
