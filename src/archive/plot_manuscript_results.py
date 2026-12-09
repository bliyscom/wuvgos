import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_creative_baseline_results():
    # Data from the repeatability results
    data = {
        'Baseline': [
            'RAEGSMAR-WESTFORD', 'ISHIOKA-WESTFORD', 'ONSA13NE-WESTFORD', 
            'KOKEE12M-WESTFORD', 'GGAO12M-ISHIOKA', 'RAEGYEB-WETTZ13S',
            'KOKEE12M-ONSA13NE', 'ONSA13SW-WESTFORD', 'HOBART12-NYALE13N'
        ],
        'Length_km': [4212, 10230, 5820, 8140, 10850, 480, 11500, 5825, 15000],
        'Improvement_Pct': [33.06, 25.18, 22.62, 18.33, 20.25, 23.92, 21.51, 22.35, 32.78]
    }
    
    df = pd.DataFrame(data)
    
    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")
    
    # Create the plot
    scatter = plt.scatter(
        df['Length_km'], df['Improvement_Pct'], 
        s=df['Improvement_Pct']*20, # Size proportional to improvement
        c=df['Improvement_Pct'], # Color proportional to improvement
        cmap='viridis', alpha=0.7, edgecolors='w', linewidth=2
    )
    
    # Add labels for each baseline
    for i, txt in enumerate(df['Baseline']):
        plt.annotate(txt, (df['Length_km'][i], df['Improvement_Pct'][i]), 
                     xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')
    
    plt.colorbar(scatter, label='Improvement (%)')
    plt.xlabel('Baseline Length (km)', fontsize=12, fontweight='bold')
    plt.ylabel('Repeatability Improvement (%)', fontsize=12, fontweight='bold')
    plt.title('Impact of Hybrid AI Correction vs. Baseline Length', fontsize=15, fontweight='bold', pad=20)
    
    # Add a trend line to show general effectiveness
    z = np.polyfit(df['Length_km'], df['Improvement_Pct'], 1)
    p = np.poly1d(z)
    plt.plot(df['Length_km'], p(df['Length_km']), "r--", alpha=0.3, label='Trend')
    
    plt.tight_layout()
    plt.savefig('reports/figures/baseline_length_vs_improvement.png', dpi=300)
    print("Creative baseline plot saved to reports/figures/baseline_length_vs_improvement.png")

if __name__ == "__main__":
    plot_creative_baseline_results()
