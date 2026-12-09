"""
Phase 2: Predictive Maintenance — Final Telemetry Extraction
Extracts raw time-series hardware telemetry from all valid vgosDB archives.
Produces TWO datasets:
  1. master_maintenance_timeseries.csv  — Raw cable delay + met readings per scan
  2. master_maintenance_summary.csv     — Per-station-session health summary
"""
import os
import tarfile
import shutil
import netCDF4 as nc
import numpy as np
import pandas as pd
import struct
import sys

RAW_DIR = r"D:\VGOS_Data\raw\vgos"
TEMP_DIR = r"D:\VGOS_Data\processed\temp_maint"
OUT_TS   = r"D:\VGOS_Data\processed\master_maintenance_timeseries.csv"
OUT_SUM  = r"D:\VGOS_Data\processed\master_maintenance_summary.csv"

def is_valid_gzip(path):
    """Check if file is actually a gzip archive (not an HTML error page)."""
    if not os.path.exists(path) or os.path.getsize(path) < 50000:
        return False
    with open(path, 'rb') as f:
        return f.read(2) == b'\x1f\x8b'

def extract_session(arc_path):
    """Extract one archive and return (timeseries_rows, summary_rows)."""
    session_name = os.path.basename(arc_path).replace(".tgz", "")
    
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)
    
    with tarfile.open(arc_path, 'r:gz') as tar:
        tar.extractall(path=TEMP_DIR)
    
    # Find session root (folder containing "Observables" or station dirs)
    session_root = None
    for root, dirs, files in os.walk(TEMP_DIR):
        if "Observables" in dirs:
            session_root = root
            break
    if not session_root:
        return [], []
    
    ts_rows = []
    sum_rows = []
    
    # Find all station directories (contain Cal-Cable.nc or Met.nc)
    station_dirs = []
    for item in os.listdir(session_root):
        item_path = os.path.join(session_root, item)
        if os.path.isdir(item_path) and item not in ("Observables", "ObsTheoretical", "History", "Apriori"):
            if any(os.path.exists(os.path.join(item_path, f)) for f in ["Cal-Cable.nc", "Met.nc", "AzEl.nc"]):
                station_dirs.append((item, item_path))
    
    for st_name, st_path in station_dirs:
        cable_path = os.path.join(st_path, "Cal-Cable.nc")
        met_path   = os.path.join(st_path, "Met.nc")
        time_path  = os.path.join(st_path, "TimeUTC.nc")
        azel_path  = os.path.join(st_path, "AzEl.nc")
        
        # --- Load timestamps ---
        timestamps = None
        if os.path.exists(time_path):
            with nc.Dataset(time_path, 'r') as ds:
                if 'Second' in ds.variables:
                    timestamps = ds.variables['Second'][:].flatten()
        
        n_scans = len(timestamps) if timestamps is not None else 0
        
        # --- Load cable delay ---
        cable_vals = None
        if os.path.exists(cable_path):
            with nc.Dataset(cable_path, 'r') as ds:
                if 'Cal-Cable' in ds.variables:
                    cable_vals = ds.variables['Cal-Cable'][:].flatten()
        
        # --- Load met data ---
        temp_vals = pres_vals = hum_vals = None
        if os.path.exists(met_path):
            with nc.Dataset(met_path, 'r') as ds:
                if 'TempC' in ds.variables:
                    temp_vals = ds.variables['TempC'][:].flatten()
                if 'AtmPres' in ds.variables:
                    pres_vals = ds.variables['AtmPres'][:].flatten()
                if 'RelHum' in ds.variables:
                    hum_vals = ds.variables['RelHum'][:].flatten()
        
        # --- Load elevation ---
        elev_vals = None
        if os.path.exists(azel_path):
            with nc.Dataset(azel_path, 'r') as ds:
                for vname in ['ElTheo', 'El']:
                    if vname in ds.variables:
                        raw = ds.variables[vname][:]
                        elev_vals = raw[:, 0].flatten() if raw.ndim > 1 else raw.flatten()
                        break
        
        # --- Build time-series rows ---
        if cable_vals is not None and n_scans > 0:
            n = min(n_scans, len(cable_vals))
            for i in range(n):
                row = {
                    'Session': session_name,
                    'Station': st_name,
                    'Time_s': float(timestamps[i]) if timestamps is not None and i < len(timestamps) else np.nan,
                    'Cable_Delay_s': float(cable_vals[i]),
                }
                if temp_vals is not None and i < len(temp_vals):
                    row['TempC'] = float(temp_vals[i])
                if pres_vals is not None and i < len(pres_vals):
                    row['AtmPres_hPa'] = float(pres_vals[i])
                if hum_vals is not None and i < len(hum_vals):
                    row['RelHum_pct'] = float(hum_vals[i])
                if elev_vals is not None and i < len(elev_vals):
                    row['Elevation_rad'] = float(elev_vals[i])
                ts_rows.append(row)
        
        # --- Build summary row ---
        if cable_vals is not None and len(cable_vals) > 1:
            jitter = float(np.std(cable_vals))
            drift  = float(cable_vals[-1] - cable_vals[0])
            mean_cable = float(np.mean(cable_vals))
            max_cable = float(np.max(cable_vals))
            min_cable = float(np.min(cable_vals))
            
            sum_row = {
                'Session': session_name,
                'Station': st_name,
                'Cable_Mean_s': mean_cable,
                'Cable_Jitter_s': jitter,
                'Cable_Drift_s': drift,
                'Cable_Max_s': max_cable,
                'Cable_Min_s': min_cable,
                'Cable_Range_s': max_cable - min_cable,
                'Avg_TempC': float(np.nanmean(temp_vals)) if temp_vals is not None else np.nan,
                'Avg_Pres_hPa': float(np.nanmean(pres_vals)) if pres_vals is not None else np.nan,
                'Avg_Hum_pct': float(np.nanmean(hum_vals)) if hum_vals is not None else np.nan,
                'Scan_Count': len(cable_vals),
                'Hardware_Health_Index': 1.0 / (jitter * 1e12 + 1e-6),
            }
            sum_rows.append(sum_row)
    
    return ts_rows, sum_rows

def main():
    print("=" * 70)
    print("PHASE 2: PREDICTIVE MAINTENANCE — FINAL TELEMETRY EXTRACTION")
    print("=" * 70)
    
    # 1. Validate archives
    archives = sorted([
        os.path.join(RAW_DIR, f) for f in os.listdir(RAW_DIR)
        if f.endswith('.tgz') and is_valid_gzip(os.path.join(RAW_DIR, f))
    ])
    
    print(f"\nFound {len(archives)} valid archives in {RAW_DIR}")
    if not archives:
        print("FATAL: No valid archives found. Aborting.")
        sys.exit(1)
    
    # 2. Process each
    all_ts = []
    all_sum = []
    
    for i, arc in enumerate(archives):
        name = os.path.basename(arc).replace('.tgz', '')
        print(f"\n[{i+1}/{len(archives)}] {name}...", end=" ", flush=True)
        try:
            ts, sm = extract_session(arc)
            all_ts.extend(ts)
            all_sum.extend(sm)
            print(f"OK — {len(ts)} scans, {len(sm)} stations")
        except Exception as e:
            print(f"FAIL — {e}")
        finally:
            if os.path.exists(TEMP_DIR):
                shutil.rmtree(TEMP_DIR)
    
    # 3. Save
    print("\n" + "=" * 70)
    if all_ts:
        df_ts = pd.DataFrame(all_ts)
        df_ts.to_csv(OUT_TS, index=False)
        print(f"TIME-SERIES: {len(df_ts)} rows -> {OUT_TS}")
    
    if all_sum:
        df_sum = pd.DataFrame(all_sum)
        df_sum.to_csv(OUT_SUM, index=False)
        print(f"SUMMARY:     {len(df_sum)} rows -> {OUT_SUM}")
    
    print("=" * 70)
    print("DONE.")

if __name__ == "__main__":
    main()
