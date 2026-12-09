import os
import requests
import tarfile
import shutil
import time
import netCDF4 as nc
import numpy as np
import pandas as pd

EARTHDATA_TOKEN = "eyJ0eXAiOiJKV1QiLCJvcmlnaW4iOiJFYXJ0aGRhdGEgTG9naW4iLCJzaWciOiJlZGxqd3RwdWJrZXlfb3BzIiwiYWxnIjoiUlMyNTYifQ.eyJ0eXBlIjoiVXNlciIsInVpZCI6ImJhYmV5dG9ubnkiLCJleHAiOjE3ODMwNTk4MTMsImlhdCI6MTc3Nzg3NTgxMywiaXNzIjoiaHR0cHM6Ly91cnMuZWFydGhkYXRhLm5hc2EuZ292IiwiaWRlbnRpdHlfcHJvdmlkZXIiOiJlZGxfb3BzIiwiYWNyIjoiZWRsIiwiYXNzdXJhbmNlX2xldmVsIjozfQ.GfW5vTkIulNmN_Oz8R0ysPt8F5eGFkvRJSNlBC2GeD_qlCWH_LJ95loTDWDHSZvZFhIW7RXGP4uSs60_phm6q9vmaKORncMy4INVLkzfCxhAyTHmkxcJssGFsL2_jf38X3zcdb0euHctCU3vkORFNtgFQ66Ts-8XY94onPJo5KHejbJjLDo52m691hKKe7ruX0Wl8sxswhkmrTU688k82NMF_m_jp2pRDHNBfDFwzK4w6aFQBxGTzpKycVBf0s4MDwF2iio8iHILq2zc1ZjEEd6mEbpZ5mb8_-c6VAG5yw31hBo24ZI20gQ3m7znXwCCgOHX9kGDIhdKisLYmFAIAw"

# Full list of 2024 vo sessions (extracted from your listing)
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

TEMP_DIR = r"D:\VGOS_Data\temp_processing"
MASTER_CSV = r"D:\VGOS_Data\processed\master_vgos_2024.csv"

def process_all():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MASTER_CSV), exist_ok=True)
    
    headers = {'Authorization': f'Bearer {EARTHDATA_TOKEN}'}
    dir_url = "https://cddis.nasa.gov/archive/vlbi/ivsdata/vgosdb/2024/"
    
    # Initialize the master CSV if it doesn't exist
    if not os.path.exists(MASTER_CSV):
        pd.DataFrame(columns=['Session', 'GroupDelay', 'SNR', 'DelayTheoretical', 'DelayResidual']).to_csv(MASTER_CSV, index=False)
    
    total_obs = 0
    
    for i, filename in enumerate(VO_SESSIONS):
        print(f"\n[{i+1}/{len(VO_SESSIONS)}] Processing {filename}...")
        
        tgz_path = os.path.join(TEMP_DIR, filename)
        extract_dir = os.path.join(TEMP_DIR, filename.replace('.tgz', ''))
        
        try:
            # 1. Download
            download_url = f"{dir_url}{filename}"
            print("  -> Downloading...")
            with requests.get(download_url, headers=headers, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(tgz_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk: f.write(chunk)
            
            # 2. Extract
            print("  -> Extracting...")
            with tarfile.open(tgz_path, "r:gz") as tar:
                tar.extractall(path=extract_dir, filter='data')
            
            # Find the actual session folder inside
            session_folder = ""
            for item in os.listdir(extract_dir):
                if os.path.isdir(os.path.join(extract_dir, item)):
                    session_folder = os.path.join(extract_dir, item)
                    break
                    
            if not session_folder:
                raise Exception("Could not find session directory in archive.")
                
            # 3. Parse Data
            print("  -> Parsing NetCDF features...")
            group_delay_path = os.path.join(session_folder, "Observables", "GroupDelay_bX.nc")
            snr_path = os.path.join(session_folder, "Observables", "SNR_bX.nc")
            delay_theo_path = os.path.join(session_folder, "ObsTheoretical", "DelayTheoretical.nc")
            
            if os.path.exists(group_delay_path) and os.path.exists(snr_path) and os.path.exists(delay_theo_path):
                def get_var(path):
                    with nc.Dataset(path, 'r') as ds:
                        var_name = [v for v in ds.variables if ds.variables[v].dtype in [np.float32, np.float64]][0]
                        return ds.variables[var_name][:].flatten()
                
                gd = get_var(group_delay_path)
                snr = get_var(snr_path)
                dt = get_var(delay_theo_path)
                
                min_len = min(len(gd), len(snr), len(dt))
                df = pd.DataFrame({
                    'Session': [filename.replace('.tgz', '')] * min_len,
                    'GroupDelay': gd[:min_len],
                    'SNR': snr[:min_len],
                    'DelayTheoretical': dt[:min_len]
                })
                
                df.replace([np.inf, -np.inf], np.nan, inplace=True)
                df.dropna(inplace=True)
                df['DelayResidual'] = df['GroupDelay'] - df['DelayTheoretical']
                
                # Append to master CSV
                df.to_csv(MASTER_CSV, mode='a', header=False, index=False)
                
                print(f"  -> Success! Extracted {len(df)} valid observations. Appended to master CSV.")
                total_obs += len(df)
            else:
                print("  -> Warning: Required NetCDF files missing in this session.")
                
        except Exception as e:
            print(f"  -> Error processing {filename}: {e}")
            
        finally:
            # 4. CLEANUP (The Magic Step)
            print("  -> Cleaning up massive raw files...")
            if os.path.exists(tgz_path):
                os.remove(tgz_path)
            if os.path.exists(extract_dir):
                shutil.rmtree(extract_dir)
                
        time.sleep(2) # Polite delay
        
    print(f"\n=== BATCH PROCESSING COMPLETE ===")
    print(f"Master Dataset saved to: {MASTER_CSV}")
    print(f"Total Observations Collected: {total_obs}")
    print("Zero storage footprint left behind!")

if __name__ == "__main__":
    process_all()
