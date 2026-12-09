import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import json

def plot_vgos_network_graph():
    # Load data to get baselines
    MASTER_V3_CSV = r"D:\VGOS_Data\processed\master_vgos_2024_v3.csv"
    if not os.path.exists(MASTER_V3_CSV): return
    
    df = pd.read_csv(MASTER_V3_CSV)
    baselines = df.groupby(['Station1', 'Station2']).size().reset_index(name='counts')
    
    # Load coords for node positioning (approximate lat/lon)
    # We'll use a simple spring layout since we want a "creative" graph, not a map
    G = nx.Graph()
    
    for _, row in baselines.iterrows():
        G.add_edge(row['Station1'], row['Station2'], weight=row['counts'])
    
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=1.5, iterations=50) # Creative layout
    
    # Node sizes based on degree (how many baselines they connect to)
    node_sizes = [v * 1000 for v in dict(G.degree()).values()]
    
    # Edge widths based on observation count
    edge_widths = [np.log1p(w) * 2 for w in baselines['counts']]
    
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='skyblue', alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color='gray', alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
    
    plt.title("The Global VGOS Observational Network (2024)", fontsize=15, fontweight='bold')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('reports/figures/vgos_network_graph.png', dpi=300)
    print("Network graph saved to reports/figures/vgos_network_graph.png")

import os
import numpy as np
if __name__ == "__main__":
    plot_vgos_network_graph()
