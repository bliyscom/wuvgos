import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

MASTER_V3_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"

def validate_loso():
    print("--- Leave-One-Session-Out (LOSO) Validation ---")
    if not os.path.exists(MASTER_V3_CSV):
        print("Error: V3 Dataset not found.")
        return

    df = pd.read_csv(MASTER_V3_CSV)
    
    # Feature Engineering
    df['DelayResidual'] = df['GroupDelay'] - df['DelayTheo']
    df['MF1'] = 1.0 / np.sin(np.radians(np.clip(df['Elev1'], 5, 90)))
    df['MF2'] = 1.0 / np.sin(np.radians(np.clip(df['Elev2'], 5, 90)))
    df['MF_Diff'] = df['MF2'] - df['MF1']
    df['Temp_Diff'] = df['Temp2'] - df['Temp1']
    df['Pres_Diff'] = df['Pres2'] - df['Pres1']
    df['Hour_Sin'] = np.sin(2 * np.pi * df['HourOfDay'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['HourOfDay'] / 24)
    
    num_features = ['SNR', 'MF1', 'MF2', 'MF_Diff', 'Temp1', 'Pres1', 'Hum1', 'Temp2', 'Pres2', 'Hum2', 'Temp_Diff', 'Pres_Diff', 'Hour_Sin', 'Hour_Cos']
    cat_features = ['Station1', 'Station2']
    
    sessions = df['Session'].unique()
    loso_results = []

    print(f"Total Sessions for Validation: {len(sessions)}")
    
    for test_session in sessions:
        print(f"\nValidating on Session: {test_session}")
        
        train_df = df[df['Session'] != test_session]
        test_df = df[df['Session'] == test_session]
        
        X_train = train_df[num_features + cat_features]
        y_train = train_df['DelayResidual']
        X_test = test_df[num_features + cat_features]
        y_test = test_df['DelayResidual']
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), num_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
            ])
        
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', xgb.XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=8,
                reg_lambda=1.0,
                tree_method='hist',
                random_state=42
            ))
        ])
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        loso_results.append({'Session': test_session, 'R2': r2, 'MAE': mae})
        print(f"  Results: R2 = {r2:.4f}, MAE = {mae:.6f}s")

    results_df = pd.DataFrame(loso_results)
    print("\n" + "="*30)
    print("FINAL LOSO VALIDATION SUMMARY")
    print("="*30)
    print(results_df)
    print(f"\nAverage LOSO R2 Score: {results_df['R2'].mean():.4f}")
    
    # Visualization
    plt.figure(figsize=(10, 6))
    plt.bar(results_df['Session'], results_df['R2'], color='skyblue')
    plt.xticks(rotation=45)
    plt.ylabel('R2 Score')
    plt.title('AI Generalization Across Different VGOS Sessions (LOSO)')
    plt.tight_layout()
    plt.savefig('reports/figures/loso_validation_v3.png')
    print("\nLOSO Validation Plot saved to: reports/figures/loso_validation_v3.png")

if __name__ == "__main__":
    validate_loso()
