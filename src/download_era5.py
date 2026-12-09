import cdsapi
import pandas as pd
import os

# Initialize the client
c = cdsapi.Client()

output_dir = r"D:\VGOS_Data\ERA5"
os.makedirs(output_dir, exist_ok=True)

# List of dates extracted from the VGOS sessions
dates_str = [
    '20240103', '20240117', '20240214', '20240228', '20240306', '20240320',
    '20240327', '20240403', '20240417', '20240424', '20240508', '20240522',
    '20240529', '20240626', '20240710', '20240717', '20240731', '20240807',
    '20240821', '20240904', '20240925', '20241009', '20241016', '20241113'
]

# Convert to a format suitable for the API
# We can download month by month or day by day. To avoid large single files and timeouts, day by day is best.

for d in dates_str:
    year = d[:4]
    month = d[4:6]
    day = d[6:]
    
    out_file = os.path.join(output_dir, f"era5_tcwv_{d}.nc")
    
    if os.path.exists(out_file):
        print(f"Skipping {d}, already downloaded.")
        continue
        
    print(f"Downloading ERA5 data for {year}-{month}-{day}...")
    
    try:
        c.retrieve(
            'reanalysis-era5-single-levels',
            {
                'product_type': 'reanalysis',
                'variable': [
                    'total_column_water_vapour',
                ],
                'year': year,
                'month': month,
                'day': day,
                'time': [
                    '00:00', '01:00', '02:00',
                    '03:00', '04:00', '05:00',
                    '06:00', '07:00', '08:00',
                    '09:00', '10:00', '11:00',
                    '12:00', '13:00', '14:00',
                    '15:00', '16:00', '17:00',
                    '18:00', '19:00', '20:00',
                    '21:00', '22:00', '23:00',
                ],
                'format': 'netcdf',
            },
            out_file)
        print(f"Saved to {out_file}")
    except Exception as e:
        print(f"Failed to download {d}: {e}")
