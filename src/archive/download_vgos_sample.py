import ftplib
import os

def download_vgos_sample(download_dir="data/raw/vgos"):
    """
    Connects to the BKG public FTP server and downloads a sample VGOS dataset.
    We use BKG to avoid the NASA Earthdata Login requirement for initial exploration.
    """
    os.makedirs(download_dir, exist_ok=True)
    
    ftp_host = "ivs.bkg.bund.de"
    # VGOS vgosDB files are typically in pub/vlbi/ivsdata/vgosdb
    # Let's try to list the contents of the 2023 or 2024 directory
    year = "2024"
    remote_dir = f"/pub/vlbi/ivsdata/vgosdb/{year}"
    
    print(f"Connecting to FTP server: {ftp_host}")
    try:
        ftp = ftplib.FTP(ftp_host)
        ftp.login() # Anonymous login
        print(f"Successfully connected and logged in.")
        
        ftp.cwd(remote_dir)
        files = ftp.nlst()
        
        # Filter for vgosDB files (usually tar.gz)
        vgos_files = [f for f in files if f.endswith('.tar.gz')]
        
        if not vgos_files:
            print("No vgosDB files found in this directory.")
            return
            
        # Download the first sample file we find
        sample_file = vgos_files[0]
        local_path = os.path.join(download_dir, sample_file)
        
        print(f"Downloading sample file: {sample_file} to {local_path}...")
        with open(local_path, "wb") as f:
            ftp.retrbinary(f"RETR {sample_file}", f.write)
            
        print("Download complete!")
        ftp.quit()
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    download_vgos_sample()
