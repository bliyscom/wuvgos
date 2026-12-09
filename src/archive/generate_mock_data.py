import os
import numpy as np
import pandas as pd

def generate_mock_calibration_data(output_dir="data/processed", num_samples=10000):
    """
    Generates a synthetic dataset mimicking VGOS observation data combined with
    meteorological data for testing the hybrid tropospheric calibration pipeline.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    np.random.seed(42)
    
    # 1. Feature Generation
    # Elevation angles between 5 and 90 degrees
    elevation_deg = np.random.uniform(5, 90, num_samples)
    elevation_rad = np.radians(elevation_deg)
    
    # Meteorological variables
    temperature_k = np.random.normal(288.15, 10, num_samples)  # approx 15 C
    pressure_hpa = np.random.normal(1013.25, 20, num_samples)
    humidity_percent = np.random.uniform(20, 100, num_samples)
    water_vapor_pressure_hpa = (humidity_percent / 100.0) * np.exp(20.386 - 5132 / temperature_k)
    
    # 2. Simulated Physics Model (Simplified Saastamoinen + Mapping Function)
    # Zenith Hydrostatic Delay (ZHD) ~ 2.3m at sea level
    zhd_sim = 0.0022768 * pressure_hpa
    
    # Zenith Wet Delay (ZWD) ~ highly variable, dependent on water vapor
    zwd_sim = 0.002277 * (1255 / temperature_k + 0.05) * water_vapor_pressure_hpa
    
    # Simple mapping function (1 / sin(elevation))
    mapping_function = 1.0 / np.sin(elevation_rad)
    
    # Modeled total delay
    modeled_delay = (zhd_sim + zwd_sim) * mapping_function
    
    # 3. Simulate "True" Observations with Unmodeled Residuals
    # In reality, mapping functions are imperfect, especially at low elevations
    # Let's introduce a non-linear residual that depends on temp, humidity, and low elevation
    
    unmodeled_residual = (
        0.05 * (mapping_function ** 1.5) * (humidity_percent / 100.0) + 
        np.random.normal(0, 0.02, num_samples) # Random noise
    )
    
    observed_delay = modeled_delay + unmodeled_residual
    
    # 4. Construct DataFrame
    df = pd.DataFrame({
        'elevation_deg': elevation_deg,
        'temperature_k': temperature_k,
        'pressure_hpa': pressure_hpa,
        'humidity_percent': humidity_percent,
        'water_vapor_pressure_hpa': water_vapor_pressure_hpa,
        'observed_delay_m': observed_delay,
        'modeled_delay_m': modeled_delay, # We'll pretend the baseline model outputs this
        'true_residual_m': unmodeled_residual
    })
    
    output_path = os.path.join(output_dir, 'vgos_mock_dataset.csv')
    df.to_csv(output_path, index=False)
    print(f"Mock dataset generated at: {output_path}")
    print(df.head())

if __name__ == "__main__":
    generate_mock_calibration_data()
