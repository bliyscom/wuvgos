import os
import netCDF4 as nc
import pandas as pd
import numpy as np

EXTRACTED_DIR = r"D:\VGOS_Data\processed\vgos_extracted"
MAINTENANCE_CSV = r"D:\VGOS_Data\processed\master_maintenance_2024.csv"

def extract_maintenance_telemetry():
    print("--- Extracting Phase 2 Maintenance Telemetry (Real Hardware Data) ---")
    
    all_records = []
    
    sessions = [d for d in os.listdir(EXTRACTED_DIR) if os.path.isdir(os.path.join(EXTRACTED_DIR, d))]
    
    for session in sessions:
        print(f"Processing Session: {session}")
        session_path = os.path.join(EXTRACTED_DIR, session)
        
        # Identify stations in this session (looking for folders with AzEl.nc)
        stations = []
        for item in os.listdir(session_path):
            st_path = os.path.join(session_path, item)
            if os.path.isdir(st_path) and os.path.exists(os.path.join(st_path, "AzEl.nc")):
                stations.append(item)
        
        for station in stations:
            st_dir = os.path.join(session_path, station)
            cable_path = os.path.join(st_dir, "Cal-Cable.nc")
            met_path = os.path.join(st_dir, "Met.nc")
            time_path = os.path.join(st_dir, "TimeUTC.nc")
            
            if not os.path.exists(cable_path) or not os.path.exists(time_path):
                continue
            
            try:
                # 1. Load Cable Delay
                with nc.Dataset(cable_path, 'r') as ds:
                    cable_data = ds.variables['Cal-Cable'][:]
                    # Cable delay is usually in seconds, very small values
                
                # 2. Load Time
                with nc.Dataset(time_path, 'r') as ds:
                    times = ds.variables['Second'][:]
                
                # 3. Load Temperature (Optional for Correlation)
                temp_data = None
                if os.path.exists(met_path):
                    with nc.Dataset(met_path, 'r') as ds:
                        if 'TempC' in ds.variables:
                            temp_data = ds.variables['TempC'][:]
                
                # Create a local dataframe for this station-session
                st_df = pd.DataFrame({'time': times, 'cable_delay': cable_data.flatten()})
                if temp_data is not None and len(temp_data) == len(st_df):
                    st_df['temp'] = temp_data.flatten()
                
                # Calculate Health Metrics
                # - Cable Jitter (Std Dev of delay)
                # - Cable Drift (Rate of change)
                jitter = st_df['cable_delay'].std()
                drift = (st_df['cable_delay'].iloc[-1] - st_df['cable_delay'].iloc[0]) if len(st_df) > 1 else 0
                avg_temp = st_df['temp'].mean() if 'temp' in st_df else np.nan
                
                all_records.append({
                    'Session': session,
                    'Station': station,
                    'Cable_Jitter_s': jitter,
                    'Cable_Drift_s': drift,
                    'Avg_Temp_C': avg_temp,
                    'Obs_Count': len(st_df)
                })
                
            except Exception as e:
                print(f"  !! Error in {station}: {e}")

    if all_records:
        df = pd.DataFrame(all_records)
        df.to_csv(MAINTENANCE_CSV, index=False)
        print(f"\nSUCCESS: Maintenance dataset created with {len(df)} records.")
        print(f"Saved to: {MAINTENANCE_CSV}")
    else:
        print("No maintenance data found.")

if __name__ == "__main__":
    extract_maintenance_telemetry()
