import os
import cdsapi

def download_era5_subset():
    """
    Downloads a highly targeted subset of ERA5 meteorological data
    to conserve disk space, saving it directly to the D: drive.
    """
    output_dir = r"D:\VGOS_Data\raw\meteo"
    os.makedirs(output_dir, exist_ok=True)
    
    # We download data only for a tiny bounding box around Walailak University, Thailand
    # Coordinates approx: 8.64°N, 99.89°E
    # Bounding box: [North, West, South, East]
    area_thailand_station = [9.0, 99.5, 8.0, 100.5]
    
    output_file = os.path.join(output_dir, "era5_subset_sample.nc")
    
    c = cdsapi.Client()
    
    print(f"Requesting targeted ERA5 data subset...")
    print(f"This will download a very small NetCDF file to: {output_file}")
    
    c.retrieve(
        'reanalysis-era5-single-levels',
        {
            'product_type': 'reanalysis',
            'format': 'netcdf',
            'variable': [
                '2m_temperature', 'surface_pressure', 'total_column_water_vapour'
            ],
            'year': '2024',
            'month': '01',
            'day': '01', # Just one day for the sample
            'time': [
                '00:00', '06:00', '12:00', '18:00',
            ],
            'area': area_thailand_station,
        },
        output_file)

    print("Download complete!")

if __name__ == "__main__":
    download_era5_subset()
