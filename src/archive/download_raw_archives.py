import os
import subprocess

RAW_DIR = r"D:\VGOS_Data\raw\vgos"
SESSIONS_LIST = [
    "20240101-p24001", "20240103-vo4003", "20240117-vo4017", "20240124-vo4024",
    "20240214-vo4045", "20240228-vo4059", "20240306-vo4066", "20240320-vo4080",
    "20240327-vo4087", "20240403-vo4094", "20240417-vo4108", "20240424-vo4115",
    "20240508-vo4129", "20240522-vo4143", "20240529-vo4150", "20240605-vo4157",
    "20240612-vr2402", "20240626-vo4178", "20240710-vo4192", "20240717-vo4199",
    "20240724-vo4206", "20240731-vo4213", "20240807-vo4220", "20240821-vo4234",
    "20240904-vo4248", "20240918-vo4262", "20240925-vo4269", "20241009-vo4283",
    "20241016-vo4290", "20241106-vo4311", "20241113-vo4318", "20241120-vo4325",
    "20241204-vo4339", "20241211-vo4346"
]

def download_all_vgos_raw():
    print(f"--- Downloading {len(SESSIONS_LIST)} VGOS Sessions to {RAW_DIR} ---")
    os.makedirs(RAW_DIR, exist_ok=True)
    
    for session in SESSIONS_LIST:
        filename = f"{session}.tgz"
        target_path = os.path.join(RAW_DIR, filename)
        
        if os.path.exists(target_path) and os.path.getsize(target_path) > 1000000:
            print(f"  -> {filename} already exists, skipping.")
            continue
            
        # Corrected path provided by user: /ivsdata/vgosdb/
        url = f"https://cddis.nasa.gov/archive/vlbi/ivsdata/vgosdb/2024/{filename}"
        print(f"  -> Downloading {filename} with Trusted Auth...")
        
        token = "eyJ0eXAiOiJKV1QiLCJvcmlnaW4iOiJFYXJ0aGRhdGEgTG9naW4iLCJzaWciOiJlZGxqd3RwdWJrZXlfb3BzIiwiYWxnIjoiUlMyNTYifQ.eyJ0eXBlIjoiVXNlciIsInVpZCI6ImJhYmV5dG9ubnkiLCJleHAiOjE3ODMxNDQzNTcsImlhdCI6MTc3Nzk2MDM1NywiaXNzIjoiaHR0cHM6Ly91cnMuZWFydGhkYXRhLm5hc2EuZ292IiwiaWRlbnRpdHlfcHJvdmlkZXIiOiJlZGxfb3BzIiwiYWNyIjoiZWRsIiwiYXNzdXJhbmNlX2xldmVsIjozfQ.jRJAyhKS6Gq9lG8IiFM85CHIzcylrYrFucvC51T6LWOggDsoFFvz7shthHnN-sfna--uZV5fKeQA0AlM2u2zOGvuFUPkRDieJOhlupgb8lSDZHD4VwjVIf7S7hvhwCY7nAGzM_ucbLWfRg8VkBUZ8QsMhE7_LDIhRxL4Aw3BCuDKYVLBak6StCqs90ULOXxlYSw6TAt2Dakdz6B34ewAeDNeRSQDb_axr_06w_mvD_EqaSeld3y8l9Rq3W_GqbYpIrtOA4-iwoNEPi2ZFJhel59KDD-J655s1PTrO2m_4DJv2HR98m9wYHeQn6pNGGiM2Lr0a_o84eAavhzF8MNjQg"
        
        # Using curl with --location-trusted to pass headers across redirects
        cmd = ["curl.exe", "-L", "--location-trusted", "-H", f"Authorization: Bearer {token}", "-o", target_path, url]
        subprocess.run(cmd)

if __name__ == "__main__":
    download_all_vgos_raw()
