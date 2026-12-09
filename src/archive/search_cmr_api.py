import requests
import json
import os

def search_vgos_cmr():
    """
    Professionally queries the NASA EarthData CMR (Common Metadata Repository) API 
    to locate high-quality VGOS datasets without relying on fragile HTML scraping.
    """
    # CMR API endpoint for granule searches
    cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
    
    # We search for the specific collection or keywords related to VGOS
    params = {
        "keyword": "VGOS",
        "page_size": 10,
        "temporal": "2024-01-01T00:00:00Z,2024-06-01T00:00:00Z" # Search first half of 2024
    }
    
    print("Querying NASA EarthData CMR API for official VGOS records...")
    response = requests.get(cmr_url, params=params)
    
    if response.status_code == 200:
        data = response.json()
        granules = data['feed']['entry']
        
        print(f"Found {len(granules)} official VGOS records.")
        
        download_links = []
        for g in granules:
            # Find the actual download link in the metadata
            for link in g.get('links', []):
                if 'href' in link and (link['href'].endswith('.tgz') or link['href'].endswith('.tar.gz')):
                    download_links.append(link['href'])
                    
        if download_links:
            print("\nFound the following secure download links:")
            for link in download_links[:5]:
                print(f"- {link}")
            return download_links
        else:
            print("No direct .tgz or .tar.gz download links found in the CMR metadata.")
    else:
        print(f"CMR API Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    search_vgos_cmr()
