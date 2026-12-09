import os
import requests
import tarfile
import shutil
import time
import netCDF4 as nc
import numpy as np
import pandas as pd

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

TEMP_DIR = r"D:\VGOS_Data\temp_processing_v2"
MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v2.csv"

def get_var_nc(path):
    if not os.path.exists(path): return None
    try:
        with nc.Dataset(path, 'r') as ds:
            # Look for variables that likely contain the core data
            target_vars = [v for v in ds.variables if 'NumObs' in ds.variables[v].dimensions or 'NumStatScan' in ds.variables[v].dimensions]
            if target_vars:
                # Prioritize ElTheo for AzEl files
                if 'ElTheo' in ds.variables: return ds.variables['ElTheo'][:]
                return ds.variables[target_vars[0]][:]
    except Exception: pass
    return None

def process_v2():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MASTER_CSV), exist_ok=True)
    
    headers = {'Authorization': f'Bearer {EARTHDATA_TOKEN}'}
    dir_url = "https://cddis.nasa.gov/archive/vlbi/ivsdata/vgosdb/2024/"
    
    columns = ['Session', 'GroupDelay', 'SNR', 'DelayTheo', 'Station1', 'Station2', 'Elev1', 'Elev2', 'HourOfDay']
    pd.DataFrame(columns=columns).to_csv(MASTER_CSV, index=False)
    
    for i, filename in enumerate(VO_SESSIONS):
        print(f"\n[{i+1}/{len(VO_SESSIONS)}] Syncing {filename}...")
        tgz_path = os.path.join(TEMP_DIR, filename)
        extract_dir = os.path.join(TEMP_DIR, filename.replace('.tgz', ''))
        
        try:
            # 1. Download
            with requests.get(f"{dir_url}{filename}", headers=headers, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(tgz_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk: f.write(chunk)
            
            # 2. Extract
            with tarfile.open(tgz_path, "r:gz") as tar:
                tar.extractall(path=extract_dir)
            
            session_folder = ""
            for item in os.listdir(extract_dir):
                full = os.path.join(extract_dir, item)
                if os.path.isdir(full) and os.path.exists(os.path.join(full, "Observables")):
                    session_folder = full; break
            if not session_folder: continue
            
            # 3. TIME-SYNCED PARSING
            gd = get_var_nc(os.path.join(session_folder, "Observables", "GroupDelay_bX.nc")).flatten()
            snr = get_var_nc(os.path.join(session_folder, "Observables", "SNR_bX.nc")).flatten()
            dt = get_var_nc(os.path.join(session_folder, "ObsTheoretical", "DelayTheoretical.nc")).flatten()
            
            # Load Observation Timestamps
            with nc.Dataset(os.path.join(session_folder, "Observables", "TimeUTC.nc"), 'r') as ds:
                obs_times = ds.variables['Second'][:] # Seconds since start of session
            
            # Load Station Names
            with nc.Dataset(os.path.join(session_folder, "Observables", "Baseline.nc"), 'r') as ds:
                b_raw = ds.variables['Baseline'][:]
                stations = [["".join([c.decode('utf-8').strip() for c in b[0]]), 
                             "".join([c.decode('utf-8').strip() for c in b[1]])] for b in b_raw]
            
            # Elevation Profiles per Station
            st_elev_dfs = {}
            for st_name in set([s for p in stations for s in p]):
                st_dir = os.path.join(session_folder, st_name)
                # Need station-specific time tag to match ElTheo
                # Usually in station_name/TimeUTC.nc
                st_time_path = os.path.join(st_dir, "TimeUTC.nc")
                st_el_path = os.path.join(st_dir, "AzEl.nc")
                
                if os.path.exists(st_time_path) and os.path.exists(st_el_path):
                    with nc.Dataset(st_time_path, 'r') as ds:
                        st_times = ds.variables['Second'][:]
                    with nc.Dataset(st_el_path, 'r') as ds:
                        # Index 0 is Elevation value
                        st_els = ds.variables['ElTheo'][:, 0]
                    
                    st_elev_dfs[st_name] = pd.DataFrame({'time': st_times, 'elev': st_els}).sort_values('time')
            
            # Assembly using Temporal Join (asof-merge)
            obs_df = pd.DataFrame({
                'time': obs_times, 'gd': gd, 'snr': snr, 'dt': dt,
                'st1': [s[0] for s in stations], 'st2': [s[1] for s in stations]
            })
            
            # Match Elevation for Station 1 and Station 2
            for st_idx in ['1', '2']:
                for st_name, elev_df in st_elev_dfs.items():
                    mask = obs_df[f'st{st_idx}'] == st_name
                    if mask.any():
                        matched = pd.merge_asof(obs_df[mask].sort_values('time'), elev_df, on='time', direction='nearest')
                        obs_df.loc[mask, f'elev{st_idx}'] = matched['elev'].values
            
            obs_df.dropna(subset=['elev1', 'elev2'], inplace=True)
            
            # Export
            res_df = pd.DataFrame({
                'Session': [filename.replace('.tgz', '')] * len(obs_df),
                'GroupDelay': obs_df['gd'], 'SNR': obs_df['snr'], 'DelayTheo': obs_df['dt'],
                'Station1': obs_df['st1'], 'Station2': obs_df['st2'],
                'Elev1': obs_df['elev1'], 'Elev2': obs_df['elev2'], 'HourOfDay': (obs_df['time']/3600)%24
            })
            res_df.to_csv(MASTER_CSV, mode='a', header=False, index=False)
            print(f"  -> SUCCESS: Added {len(res_df)} time-synced geometry-aware observations.")
            
        except Exception as e:
            print(f"  !! Error: {e}")
        finally:
            if os.path.exists(tgz_path): os.remove(tgz_path)
            if os.path.exists(extract_dir): shutil.rmtree(extract_dir)

if __name__ == "__main__":
    process_v2()
