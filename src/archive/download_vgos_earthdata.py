import os
import requests
import time

def download_specific_vgos_sessions(token, session_files):
    """
    Professionally downloads specific, high-quality VGOS operational (vo) 
    sessions based on the verified CDDIS directory listing.
    """
    output_dir = r"D:\VGOS_Data\raw\vgos"
    os.makedirs(output_dir, exist_ok=True)
    
    headers = {
        'Authorization': f'Bearer {token}'
    }
    
    dir_url = "https://cddis.nasa.gov/archive/vlbi/ivsdata/vgosdb/2024/"
    print(f"Targeting {len(session_files)} high-capacity VGOS sessions from NASA CDDIS...")
    
    for filename in session_files:
        download_url = f"{dir_url}{filename}"
        output_path = os.path.join(output_dir, filename)
        
        if os.path.exists(output_path):
            print(f"  [Skip] {filename} already exists locally.")
            continue
            
        print(f"  [Downloading] {filename}...")
        try:
            with requests.get(download_url, headers=headers, stream=True, timeout=20) as r:
                r.raise_for_status()
                with open(output_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            print(f"  -> Finished {filename}")
        except Exception as e:
            print(f"  -> Error downloading {filename}: {e}")
            
        # Small delay to be polite to the server
        time.sleep(2)
        
    print("\nDataset acquisition complete. Data is safely stored on Drive D:.")

if __name__ == "__main__":
    EARTHDATA_TOKEN = "eyJ0eXAiOiJKV1QiLCJvcmlnaW4iOiJFYXJ0aGRhdGEgTG9naW4iLCJzaWciOiJlZGxqd3RwdWJrZXlfb3BzIiwiYWxnIjoiUlMyNTYifQ.eyJ0eXBlIjoiVXNlciIsInVpZCI6ImJhYmV5dG9ubnkiLCJleHAiOjE3ODMwNTk4MTMsImlhdCI6MTc3Nzg3NTgxMywiaXNzIjoiaHR0cHM6Ly91cnMuZWFydGhkYXRhLm5hc2EuZ292IiwiaWRlbnRpdHlfcHJvdmlkZXIiOiJlZGxfb3BzIiwiYWNyIjoiZWRsIiwiYXNzdXJhbmNlX2xldmVsIjozfQ.GfW5vTkIulNmN_Oz8R0ysPt8F5eGFkvRJSNlBC2GeD_qlCWH_LJ95loTDWDHSZvZFhIW7RXGP4uSs60_phm6q9vmaKORncMy4INVLkzfCxhAyTHmkxcJssGFsL2_jf38X3zcdb0euHctCU3vkORFNtgFQ66Ts-8XY94onPJo5KHejbJjLDo52m691hKKe7ruX0Wl8sxswhkmrTU688k82NMF_m_jp2pRDHNBfDFwzK4w6aFQBxGTzpKycVBf0s4MDwF2iio8iHILq2zc1ZjEEd6mEbpZ5mb8_-c6VAG5yw31hBo24ZI20gQ3m7znXwCCgOHX9kGDIhdKisLYmFAIAw"
    
    # We select 3 full VGOS Operational (vo) sessions from the user's list. 
    # These are massive multi-megabyte NetCDF archives perfect for ML training.
    target_sessions = [
        "20240117-vo4017.tgz", # Jan session (29.57MB)
        "20240214-vo4045.tgz", # Feb session (31.94MB)
        "20240306-vo4066.tgz"  # Mar session (25.23MB)
    ]
    
    download_specific_vgos_sessions(EARTHDATA_TOKEN, target_sessions)
