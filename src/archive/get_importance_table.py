import xgboost as xgb
import pandas as pd

def get_importance_table():
    model = xgb.XGBRegressor()
    model.load_model("models/vgos_hybrid_v3_final.json")
    
    # Feature names are stored in the booster but let's map them
    # Note: When loading a JSON model, feature names might be f0, f1...
    # But since I'm using the booster score, I'll just report the top 10
    
    imp = model.get_booster().get_score(importance_type='gain')
    total = sum(imp.values())
    
    # Feature mapping based on training script
    # 0: SNR, 1: MF1, 2: MF2, 3: MF_Diff, 4: MF_Pres1, 5: MF_Pres2, 
    # 6: Temp1, 7: Pres1, 8: Hum1, 9: Temp2, 10: Pres2, 11: Hum2, 
    # 12: Temp_Diff, 13: Pres_Diff, 14: Hour_Sin, 15: Hour_Cos
    
    f_map = {
        'f0': 'SNR', 'f1': 'MF1', 'f2': 'MF2', 'f3': 'MF_Diff',
        'f4': 'MF_Pres1', 'f5': 'MF_Pres2', 'f6': 'Temp1', 'f7': 'Pres1',
        'f8': 'Hum1', 'f9': 'Temp2', 'f10': 'Pres2', 'f11': 'Hum2',
        'f12': 'Temp_Diff', 'f13': 'Pres_Diff', 'f14': 'Hour_Sin', 'f15': 'Hour_Cos'
    }
    
    sorted_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    
    print("| Component | Influence (%) | Description |")
    print("| :--- | :--- | :--- |")
    for f, val in sorted_imp[:12]:
        name = f_map.get(f, f)
        pct = (val / total) * 100
        desc = "Atmospheric column thickness (Interaction)" if "Pres" in name and "MF" in name else \
               "Local hydrostatic pressure" if "Pres" in name else \
               "Baseline geometry/Mapping" if "MF" in name else \
               "Diurnal cyclic variation" if "Hour" in name else \
               "Signal quality" if "SNR" in name else "Local environmental factor"
        print(f"| **{name}** | {pct:.2f}% | {desc} |")

if __name__ == "__main__":
    get_importance_table()
