import os
import netCDF4 as nc
import pandas as pd
import numpy as np
import tarfile
import shutil
import glob

RAW_DIR = r"D:\VGOS_Data\raw\vgos"
MAINT_CSV = r"D:\VGOS_Data\processed\master_maintenance_2024.csv"
TEMP_EXTRACT = r"D:\VGOS_Data\processed\temp_maint_extract"

def extract_all_hardware_telemetry():
    print("--- Starting High-Fidelity Maintenance Telemetry Extraction ---")
    
    if os.path.exists(MAINT_CSV): os.remove(MAINT_CSV)
    
    archives = glob.glob(os.path.join(RAW_DIR, "*.tgz"))
    if not archives:
        print("No archives found in RAW_DIR. Please ensure Phase 1 downloaded them.")
        return

    all_data = []
    
    for arc in archives:
        session_name = os.path.basename(arc).replace(".tgz", "")
        print(f"Processing {session_name}...")
        
        if os.path.exists(TEMP_EXTRACT): shutil.rmtree(TEMP_EXTRACT)
        os.makedirs(TEMP_EXTRACT)
        
        try:
            with tarfile.open(arc, 'r:gz') as tar:
                tar.extractall(path=TEMP_EXTRACT)
            
            # Find all station directories (any directory containing Met.nc or Cal-Cable.nc)
            st_dirs = []
            for root, dirs, files in os.walk(TEMP_EXTRACT):
                if "Cal-Cable.nc" in files:
                    st_dirs.append(root)
            
            for st_path in st_dirs:
                st_name = os.path.basename(st_path)
                cable_file = os.path.join(st_path, "Cal-Cable.nc")
                met_file = os.path.join(st_path, "Met.nc")
                
                try:
                    with nc.Dataset(cable_file, 'r') as ds:
                        # Cable delay is a 1D or 2D array
                        cable_vals = ds.variables['Cal-Cable'][:].flatten()
                        jitter = float(np.std(cable_vals))
                        drift = float(cable_vals[-1] - cable_vals[0]) if len(cable_vals) > 1 else 0.0
                        obs_count = len(cable_vals)
                    
                    avg_temp = np.nan
                    if os.path.exists(met_file):
                        with nc.Dataset(met_file, 'r') as ds:
                            if 'TempC' in ds.variables:
                                avg_temp = float(np.mean(ds.variables['TempC'][:]))
                    
                    all_data.append({
                        'Session': session_name,
                        'Station': st_name,
                        'Cable_Jitter_s': jitter,
                        'Cable_Drift_s': drift,
                        'Avg_Temp_C': avg_temp,
                        'Hardware_Health_Index': 1.0 / (jitter * 1e12 + 1e-6), # Novel metric
                        'Obs_Count': obs_count
                    })
                except Exception as e:
                    print(f"  !! Skipping station {st_name}: {e}")
                    
        except Exception as e:
            print(f"  !! Failed to process archive {session_name}: {e}")
        finally:
            if os.path.exists(TEMP_EXTRACT): shutil.rmtree(TEMP_EXTRACT)

    if all_data:
        df = pd.DataFrame(all_data)
        df.to_csv(MAINT_CSV, index=False)
        print(f"\nSUCCESS: Extracted {len(df)} station-health records.")
        print(f"Saved to: {MAINT_CSV}")
    else:
        print("No telemetry found.")

if __name__ == "__main__":
    extract_all_hardware_telemetry()
