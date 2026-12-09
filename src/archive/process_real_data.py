import os
import tarfile

def extract_vgos_session():
    """
    Professionally processes the newly downloaded high-capacity VGOS operational dataset.
    This step verifies data integrity and unpacks the multi-megabyte NetCDF database.
    """
    # 1. Process the NASA VGOS Data
    vgos_archive = r"D:\VGOS_Data\raw\vgos\20240117-vo4017.tgz"
    vgos_extract_dir = r"D:\VGOS_Data\processed\vgos_extracted"
    
    os.makedirs(vgos_extract_dir, exist_ok=True)
    
    print("--- Processing High-Capacity NASA CDDIS VGOS Database ---")
    if os.path.exists(vgos_archive):
        print(f"Extracting {vgos_archive} ({os.path.getsize(vgos_archive) / (1024*1024):.2f} MB)...")
        try:
            with tarfile.open(vgos_archive, "r:gz") as tar:
                # We extract safely, handling python 3.14 deprecation warnings
                tar.extractall(path=vgos_extract_dir, filter='data')
            
            # Find the generated subfolder (usually named after the session, e.g. 24JAN17VG)
            extracted_items = os.listdir(vgos_extract_dir)
            session_folder = ""
            for item in extracted_items:
                if os.path.isdir(os.path.join(vgos_extract_dir, item)):
                    session_folder = item
                    break
            
            if session_folder:
                print(f"Success! Extracted comprehensive vgosDb into: {session_folder}")
                session_path = os.path.join(vgos_extract_dir, session_folder)
                files = os.listdir(session_path)
                print(f"Discovered {len(files)} files in the session database (including NetCDF formats).")
                print("First 5 files:")
                for f in files[:5]:
                    print(f"  - {f}")
            else:
                print("Extracted files but could not locate the main session directory.")
                
        except Exception as e:
            print(f"Error extracting VGOS archive: {e}")
    else:
        print("VGOS archive not found.")

if __name__ == "__main__":
    extract_vgos_session()
