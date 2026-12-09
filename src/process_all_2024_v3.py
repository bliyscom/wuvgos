import os
import subprocess
import tarfile
import shutil
import time
import netCDF4 as nc
import numpy as np
import pandas as pd

# NASA EarthData Token
EARTHDATA_TOKEN = "eyJ0eXAiOiJKV1QiLCJvcmlnaW4iOiJFYXJ0aGRhdGEgTG9naW4iLCJzaWciOiJlZGxqd3RwdWJrZXlfb3BzIiwiYWxnIjoiUlMyNTYifQ.eyJ0eXBlIjoiVXNlciIsInVpZCI6ImJhYmV5dG9ubnkiLCJleHAiOjE3ODMwODM0NzUsImlhdCI6MTc3Nzg5OTQ3NSwiaXNzIjoiaHR0cHM6Ly91cnMuZWFydGhkYXRhLm5hc2EuZ292IiwiaWRlbnRpdHlfcHJvdmlkZXIiOiJlZGxfb3BzIiwiYWNyIjoiZWRsIiwiYXNzdXJhbmNlX2xldmVsIjozfQ.BsSLPZBKFSe9Qp2BsPlTaXz-t9MV6ukpE6db4t7uTelK7ZaV6L8KKK11B4rWgNXjz_sRoIE56fbK67s1zyXxNUZtM1OJrLtXMrRTfo0itLPSuZtnsP4heTHuPoOO80W962kSTOm0JarQqy4zrJZkapTzRRjbuso8VfSrSAptM7imdJIdeEAxppTdHmRJ4Hh0gXg8K25NIH9eYb2g0HZtGrScYEvbJRBOCtMjWpU7IeOaHrwmF5TgBIEwqzBQzxOXRglrIN2uMGVYl5Pwo7T3Rwlaw3uhEdgyOryZq7YvRZYQeOpjKt_hYkPmJXL-kANMM6sBWJjsSCWPnmDgZl64gw"

VO_SESSIONS = [
    "20240103-vo4003.tgz", "20240117-vo4017.tgz", "20240124-vo4024.tgz", 
    "20240214-vo4045.tgz", "20240228-vo4059.tgz", "20240306-vo4066.tgz", 
    "20240320-vo4080.tgz", "20240327-vo4087.tgz", "20240403-vo4094.tgz", 
    "20240417-vo4108.tgz", "20240424-vo4115.tgz", "20240508-vo4129.tgz", 
    "20240522-vo4143.tgz", "20240529-vo4150.tgz", "20240605-vo4157.tgz", 
    "20240626-vo4178.tgz", "20240710-vo4192.tgz", "20240717-vo4199.tgz", 
    "20240731-vo4213.tgz", "20240807-vo4220.tgz", "20240821-vo4234.tgz", 
    "20240904-vo4248.tgz", "20240918-vo4262.tgz", "20240925-vo4269.tgz", 
    "20241009-vo4283.tgz", "20241016-vo4290.tgz", "20241106-vo4311.tgz", 
    "20241113-vo4318.tgz", "20241120-vo4325.tgz", "20241204-vo4339.tgz", 
    "20241211-vo4346.tgz"
]

RAW_DIR = r"D:\VGOS_Data\raw\vgos"
TEMP_DIR = r"D:\VGOS_Data\temp_processing_v3"
MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"

def get_var_nc(path, var_name=None):
    if not os.path.exists(path): return None
    try:
        with nc.Dataset(path, 'r') as ds:
            if var_name and var_name in ds.variables:
                return ds.variables[var_name][:]
            target_vars = [v for v in ds.variables if 'NumObs' in ds.variables[v].dimensions or 'NumStatScan' in ds.variables[v].dimensions]
            if target_vars:
                for pref in ['GroupDelay', 'SNR', 'DelayTheoretical', 'ElTheo', 'TempC', 'AtmPres', 'RelHum']:
                    if pref in ds.variables: return ds.variables[pref][:]
                return ds.variables[target_vars[0]][:]
    except Exception: pass
    return None

def download_with_curl(url, output_path):
    print(f"  -> Downloading via curl: {os.path.basename(output_path)}")
    cmd = [
        "curl.exe", "-L", "-H", f"Authorization: Bearer {EARTHDATA_TOKEN}",
        url, "--output", output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    !! Curl Error: {result.stderr}")
        return False
    return True

def process_v3():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MASTER_CSV), exist_ok=True)
    
    dir_url = "https://cddis.nasa.gov/archive/vlbi/ivsdata/vgosdb/2024/"
    columns = [
        'Session', 'GroupDelay', 'SNR', 'DelayTheo', 'Station1', 'Station2', 
        'Elev1', 'Elev2', 'Temp1', 'Pres1', 'Hum1', 'Temp2', 'Pres2', 'Hum2', 'HourOfDay'
    ]
    pd.DataFrame(columns=columns).to_csv(MASTER_CSV, index=False)
    
    for i, filename in enumerate(VO_SESSIONS):
        print(f"\n[{i+1}/{len(VO_SESSIONS)}] Processing {filename}...")
        
        # Check if already in RAW_DIR
        local_path = os.path.join(RAW_DIR, filename)
        temp_tgz = os.path.join(TEMP_DIR, filename)
        extract_dir = os.path.join(TEMP_DIR, filename.replace('.tgz', ''))
        
        target_tgz = local_path if os.path.exists(local_path) else temp_tgz
        
        try:
            # 1. Download if missing
            if not os.path.exists(target_tgz):
                if not download_with_curl(f"{dir_url}{filename}", target_tgz):
                    continue
            
            # 2. Extract
            print("  -> Extracting...")
            with tarfile.open(target_tgz, "r:gz") as tar:
                tar.extractall(path=extract_dir)
            
            session_folder = ""
            for item in os.listdir(extract_dir):
                full = os.path.join(extract_dir, item)
                if os.path.isdir(full) and os.path.exists(os.path.join(full, "Observables")):
                    session_folder = full; break
            if not session_folder: continue
            
            # 3. PARSE CORE OBSERVABLES
            gd = get_var_nc(os.path.join(session_folder, "Observables", "GroupDelay_bX.nc")).flatten()
            snr = get_var_nc(os.path.join(session_folder, "Observables", "SNR_bX.nc")).flatten()
            dt = get_var_nc(os.path.join(session_folder, "ObsTheoretical", "DelayTheoretical.nc")).flatten()
            
            if gd is None or snr is None or dt is None:
                print("  !! Error: Missing core observables.")
                continue

            with nc.Dataset(os.path.join(session_folder, "Observables", "TimeUTC.nc"), 'r') as ds:
                obs_times = ds.variables['Second'][:] 
            
            with nc.Dataset(os.path.join(session_folder, "Observables", "Baseline.nc"), 'r') as ds:
                b_raw = ds.variables['Baseline'][:]
                stations = [["".join([c.decode('utf-8').strip() for c in b[0]]), 
                             "".join([c.decode('utf-8').strip() for c in b[1]])] for b in b_raw]
            
            # 4. PARSE STATION MET DATA & ELEVATION
            st_data_dfs = {}
            for st_name in set([s for p in stations for s in p]):
                st_dir = os.path.join(session_folder, st_name)
                st_time_path = os.path.join(st_dir, "TimeUTC.nc")
                st_el_path = os.path.join(st_dir, "AzEl.nc")
                st_met_path = os.path.join(st_dir, "Met.nc")
                
                if os.path.exists(st_time_path):
                    with nc.Dataset(st_time_path, 'r') as ds:
                        st_df = pd.DataFrame({'time': ds.variables['Second'][:] })
                    
                    el_data = get_var_nc(st_el_path)
                    if el_data is not None:
                        st_df['elev'] = el_data[:, 0] if el_data.ndim > 1 else el_data
                    
                    if os.path.exists(st_met_path):
                        with nc.Dataset(st_met_path, 'r') as ds:
                            if 'TempC' in ds.variables: st_df['temp'] = ds.variables['TempC'][:]
                            if 'AtmPres' in ds.variables: st_df['pres'] = ds.variables['AtmPres'][:]
                            if 'RelHum' in ds.variables: st_df['hum'] = ds.variables['RelHum'][:]
                    
                    st_data_dfs[st_name] = st_df.sort_values('time')
            
            # 5. TEMPORAL JOIN
            obs_df = pd.DataFrame({
                'time': obs_times, 'gd': gd, 'snr': snr, 'dt': dt,
                'st1': [s[0] for s in stations], 'st2': [s[1] for s in stations]
            })
            
            for st_idx in ['1', '2']:
                for col in ['elev', 'temp', 'pres', 'hum']: obs_df[f'{col}{st_idx}'] = np.nan
                for st_name, st_df in st_data_dfs.items():
                    mask = obs_df[f'st{st_idx}'] == st_name
                    if mask.any():
                        matched = pd.merge_asof(obs_df[mask].sort_values('time'), st_df, on='time', direction='nearest')
                        for col in ['elev', 'temp', 'pres', 'hum']:
                            if col in matched.columns: obs_df.loc[mask, f'{col}{st_idx}'] = matched[col].values
            
            # 6. EXTRACT MAINTENANCE TELEMETRY (For Phase 2)
            maint_csv = r"D:\VGOS_Data\processed\master_maintenance_2024.csv"
            for st_name in set([s for p in stations for s in p]):
                st_dir = os.path.join(session_folder, st_name)
                cable_path = os.path.join(st_dir, "Cal-Cable.nc")
                if os.path.exists(cable_path):
                    with nc.Dataset(cable_path, 'r') as ds:
                        cable_vals = ds.variables['Cal-Cable'][:].flatten()
                        jitter = float(np.std(cable_vals))
                        drift = float(cable_vals[-1] - cable_vals[0]) if len(cable_vals) > 1 else 0.0
                        avg_temp = float(st_data_dfs[st_name]['temp'].mean()) if st_name in st_data_dfs and 'temp' in st_data_dfs[st_name] else np.nan
                        
                        maint_rec = pd.DataFrame([{
                            'Session': filename.replace('.tgz', ''),
                            'Station': st_name,
                            'Cable_Jitter_s': jitter,
                            'Cable_Drift_s': drift,
                            'Avg_Temp_C': avg_temp,
                            'Obs_Count': len(cable_vals)
                        }])
                        maint_rec.to_csv(maint_csv, mode='a', header=not os.path.exists(maint_csv), index=False)

            if len(obs_df) > 0:
                res_df = pd.DataFrame({
                    'Session': [filename.replace('.tgz', '')] * len(obs_df),
                    'GroupDelay': obs_df['gd'].values, 'SNR': obs_df['snr'].values, 'DelayTheo': obs_df['dt'].values,
                    'Station1': obs_df['st1'].values, 'Station2': obs_df['st2'].values,
                    'Elev1': obs_df['elev1'].values, 'Elev2': obs_df['elev2'].values,
                    'Temp1': obs_df['temp1'].values, 'Pres1': obs_df['pres1'].values, 'Hum1': obs_df['hum1'].values,
                    'Temp2': obs_df['temp2'].values, 'Pres2': obs_df['pres2'].values, 'Hum2': obs_df['hum2'].values,
                    'HourOfDay': (obs_df['time'].values / 3600) % 24
                })
                res_df.to_csv(MASTER_CSV, mode='a', header=False, index=False)
                print(f"  -> SUCCESS: Added {len(res_df)} rows.")
            
        except Exception as e:
            print(f"  !! Error in {filename}: {e}")
        finally:
            # We keep temp_tgz in RAW_DIR for persistence, only delete the extraction directory
            if os.path.exists(extract_dir): shutil.rmtree(extract_dir)

if __name__ == "__main__":
    process_v3()
