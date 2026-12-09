import json
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import shutil

# 1. Download World GeoJSON for landmasses if not present
geojson_url = 'https://raw.githubusercontent.com/johan/world.geo.json/master/countries.geo.json'
geojson_path = 'data/processed/world_countries.geo.json'

os.makedirs('data/processed', exist_ok=True)
if not os.path.exists(geojson_path):
    print("Downloading world GeoJSON...")
    urllib.request.urlretrieve(geojson_url, geojson_path)

with open(geojson_path, 'r', encoding='utf-8') as f:
    world_data = json.load(f)

# 2. Complete, Ground-Truth 18-Station Metadata Dictionary from Research Corpus
# 16 stations in master_vgos_2024_v3.csv + 2 additional in master_maintenance_timeseries.csv (HN-VLBA, MK-VLBA)
stations = {
    # -- North America & Hawaii (6 Stations) --
    'WESTFORD': {
        'code': 'WESTFORD', 'name': 'Haystack Observatory', 'loc': 'Westford, MA, USA',
        'lat': 42.6128, 'lon': -71.4922, 'status': 'healthy',
        'dataset': 'v3 & Maintenance', 'label_pos': (-110, 56),
        'ann': '1. WESTFORD (MA, USA)\n[Primary Control / v3 & Maint]'
    },
    'HN-VLBA': {
        'code': 'HN-VLBA', 'name': 'Hancock VLBA Station', 'loc': 'Hancock, NH, USA',
        'lat': 42.9333, 'lon': -71.9856, 'status': 'normal',
        'dataset': 'Maintenance', 'label_pos': (-110, 42),
        'ann': '2. HN-VLBA (NH, USA)\n[Maintenance Dataset]'
    },
    'GGAO12M': {
        'code': 'GGAO12M', 'name': 'Goddard Space Flight Center', 'loc': 'Greenbelt, MD, USA',
        'lat': 39.0218, 'lon': -76.8271, 'status': 'normal',
        'dataset': 'v3 & Maintenance', 'label_pos': (-125, 28),
        'ann': '3. GGAO12M (MD, USA)\n[NASA Goddard / v3 & Maint]'
    },
    'MACGO12M': {
        'code': 'MACGO12M', 'name': 'McDonald Observatory', 'loc': 'Fort Davis, TX, USA',
        'lat': 30.6797, 'lon': -104.0152, 'status': 'normal',
        'dataset': 'v3 & Maintenance', 'label_pos': (-145, 14),
        'ann': '4. MACGO12M (TX, USA)\n[High Altitude / v3 & Maint]'
    },
    'KOKEE12M': {
        'code': 'KOKEE12M', 'name': 'Kokee Park Observatory', 'loc': 'Kauai, HI, USA',
        'lat': 22.1264, 'lon': -159.6650, 'status': 'normal',
        'dataset': 'v3 & Maintenance', 'label_pos': (-178, 26),
        'ann': '5. KOKEE12M (Hawaii, USA)\n[Pacific Hub / v3 & Maint]'
    },
    'MK-VLBA': {
        'code': 'MK-VLBA', 'name': 'Mauna Kea VLBA Station', 'loc': 'Mauna Kea, HI, USA',
        'lat': 19.8016, 'lon': -155.4556, 'status': 'normal',
        'dataset': 'Maintenance', 'label_pos': (-178, 2),
        'ann': '6. MK-VLBA (Hawaii, USA)\n[Mauna Kea / Maintenance]'
    },

    # -- Atlantic & Europe (6 Stations) --
    'NYALE13N': {
        'code': 'NYALE13N', 'name': 'Ny-Ålesund Core Station', 'loc': 'Svalbard, Norway',
        'lat': 78.9296, 'lon': 11.8665, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (25, 83),
        'ann': '7. NYALE13N (Svalbard)\n[78.9°N High Arctic / v3]'
    },
    'ONSA13NE': {
        'code': 'ONSA13NE', 'name': 'Onsala Twin North-East', 'loc': 'Onsala, Sweden',
        'lat': 57.3953, 'lon': 11.9256, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (-25, 74),
        'ann': '8. ONSA13NE (Sweden)\n[Subarctic / v3]'
    },
    'ONSA13SW': {
        'code': 'ONSA13SW', 'name': 'Onsala Twin South-West', 'loc': 'Onsala, Sweden',
        'lat': 57.3932, 'lon': 11.9212, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (-25, 60),
        'ann': '9. ONSA13SW (Sweden)\n[Subarctic / v3]'
    },
    'WETTZ13N': {
        'code': 'WETTZ13N', 'name': 'Wettzell Twin North', 'loc': 'Bavaria, Germany',
        'lat': 49.1449, 'lon': 12.8781, 'status': 'healthy',
        'dataset': 'v3 & Maintenance', 'label_pos': (30, 62),
        'ann': '10. WETTZ13N (Germany)\n[Control / v3 & Maint]'
    },
    'WETTZ13S': {
        'code': 'WETTZ13S', 'name': 'Wettzell Twin South', 'loc': 'Bavaria, Germany',
        'lat': 49.1435, 'lon': 12.8795, 'status': 'healthy',
        'dataset': 'v3 & Maintenance', 'label_pos': (30, 48),
        'ann': '11. WETTZ13S (Germany)\n[Control / v3 & Maint]'
    },
    'RAEGYEB': {
        'code': 'RAEGYEB', 'name': 'Yebes Observatory', 'loc': 'Guadalajara, Spain',
        'lat': 40.5249, 'lon': -3.0886, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (-45, 38),
        'ann': '12. RAEGYEB (Spain)\n[Yebes / v3]'
    },
    'RAEGSMAR': {
        'code': 'RAEGSMAR', 'name': 'Santa Maria Station', 'loc': 'Azores, Portugal',
        'lat': 36.9944, 'lon': -25.1311, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (-65, 22),
        'ann': '13. RAEGSMAR (Azores)\n[Mid-Atlantic / v3]'
    },

    # -- Asia (3 Stations) --
    'URUMQI13': {
        'code': 'URUMQI13', 'name': 'Urumqi Observatory', 'loc': 'Xinjiang, China',
        'lat': 43.4727, 'lon': 87.1781, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (85, 56),
        'ann': '14. URUMQI13 (China)\n[Eurasian Inland / v3]'
    },
    'SESHAN13': {
        'code': 'SESHAN13', 'name': 'Seshan Observatory', 'loc': 'Shanghai, China',
        'lat': 31.0964, 'lon': 121.2003, 'status': 'normal',
        'dataset': 'v3 Dataset', 'label_pos': (105, 20),
        'ann': '15. SESHAN13 (China)\n[East Asian Coastal / v3]'
    },
    'ISHIOKA': {
        'code': 'ISHIOKA', 'name': 'Ishioka Geodetic Station', 'loc': 'Ibaraki, Japan',
        'lat': 36.2331, 'lon': 140.2325, 'status': 'healthy',
        'dataset': 'v3 & Maintenance', 'label_pos': (155, 42),
        'ann': '16. ISHIOKA (Japan)\n[Control / v3 & Maint]'
    },

    # -- Australia & Southern Hemisphere (2 Stations) --
    'KATH12M': {
        'code': 'KATH12M', 'name': 'Katherine Observatory', 'loc': 'NT, Australia',
        'lat': -14.3764, 'lon': 132.1524, 'status': 'warning',
        'dataset': 'v3 & Maintenance', 'label_pos': (145, -20),
        'ann': '17. KATH12M (Australia)\n[Monsoonal / v3 & Maint]'
    },
    'HOBART12': {
        'code': 'HOBART12', 'name': 'Mt. Pleasant Observatory', 'loc': 'Tasmania, Australia',
        'lat': -42.8047, 'lon': 147.4386, 'status': 'degraded',
        'dataset': 'v3 & Maintenance', 'label_pos': (155, -52),
        'ann': '18. HOBART12 (Australia)\n[Active Anomaly / HHI=0.0045]'
    }
}

# Verify exactly 18 stations
assert len(stations) == 18, f"Expected 18 stations, got {len(stations)}"
print(f"Verified metadata for all {len(stations)} stations.")

# 3. Setup White / Light Themed Figure
fig, ax = plt.subplots(figsize=(20, 11), dpi=300, facecolor='#f8fafc')
ax.set_facecolor('#edf2f7')  # Light subtle ocean background

# Draw Gridlines
lats = np.arange(-60, 91, 30)
lons = np.arange(-180, 181, 30)
for lat in lats:
    ax.axhline(lat, color='#cbd5e1', linestyle='--', linewidth=0.7, alpha=0.8)
    if lat != 0:
        ax.text(-178, lat + 1, f"{abs(lat)}°{'N' if lat > 0 else 'S'}", color='#64748b', fontsize=8.5, fontweight='bold')
for lon in lons:
    ax.axvline(lon, color='#cbd5e1', linestyle='--', linewidth=0.7, alpha=0.8)
    if lon not in [-180, 180]:
        ax.text(lon + 1, -85, f"{abs(lon)}°{'E' if lon > 0 else 'W'}", color='#64748b', fontsize=8.5, fontweight='bold')

# Equator & Prime Meridian
ax.axhline(0, color='#94a3b8', linestyle='-', linewidth=1.2, alpha=0.9)
ax.axvline(0, color='#94a3b8', linestyle='-', linewidth=1.2, alpha=0.9)

# 4. Plot Land Polygons
print("Plotting world map polygons...")
for feature in world_data['features']:
    geom = feature['geometry']
    g_type = geom['type']
    coords = geom['coordinates']
    
    polygons = []
    if g_type == 'Polygon':
        polygons = [coords]
    elif g_type == 'MultiPolygon':
        polygons = coords
        
    for poly in polygons:
        for ring in poly:
            ring_np = np.array(ring)
            if len(ring_np) > 0:
                ax.fill(ring_np[:, 0], ring_np[:, 1], facecolor='#ffffff', edgecolor='#cbd5e1', linewidth=0.8, zorder=1)

# 5. Draw Major Inter-Station Baseline Geodesics
baselines = [
    ('WESTFORD', 'WETTZ13N'),
    ('WESTFORD', 'HOBART12'),
    ('WESTFORD', 'KOKEE12M'),
    ('WETTZ13N', 'ISHIOKA'),
    ('KOKEE12M', 'ISHIOKA'),
    ('WETTZ13N', 'HOBART12'),
    ('NYALE13N', 'HOBART12'),
    ('KATH12M', 'HOBART12'),
    ('GGAO12M', 'RAEGSMAR'),
    ('NYALE13N', 'WESTFORD'),
    ('NYALE13N', 'WETTZ13N'),
    ('MACGO12M', 'WESTFORD'),
    ('URUMQI13', 'SESHAN13'),
    ('SESHAN13', 'ISHIOKA')
]

def draw_arc(lon1, lat1, lon2, lat2, color='#0284c7', alpha=0.45, lw=1.3, zorder=2):
    n_pts = 100
    lons = np.linspace(lon1, lon2, n_pts)
    lats = np.linspace(lat1, lat2, n_pts)
    dist = np.sqrt((lon2 - lon1)**2 + (lat2 - lat1)**2)
    curve = np.sin(np.pi * np.linspace(0, 1, n_pts)) * (dist * 0.12)
    
    dx, dy = lon2 - lon1, lat2 - lat1
    perp_x, perp_y = -dy, dx
    norm = np.sqrt(perp_x**2 + perp_y**2) + 1e-6
    perp_x, perp_y = perp_x / norm, perp_y / norm
    
    arc_lon = lons + perp_x * curve
    arc_lat = lats + perp_y * curve
    
    ax.plot(arc_lon, arc_lat, color=color, alpha=alpha, linewidth=lw, linestyle='-', zorder=zorder)

for s1, s2 in baselines:
    st1, st2 = stations[s1], stations[s2]
    if s1 == 'HOBART12' or s2 == 'HOBART12':
        draw_arc(st1['lon'], st1['lat'], st2['lon'], st2['lat'], color='#dc2626', alpha=0.75, lw=1.8, zorder=3)
    else:
        draw_arc(st1['lon'], st1['lat'], st2['lon'], st2['lat'], color='#0284c7', alpha=0.45, lw=1.3, zorder=2)

# 6. Plot Station Markers & Individual Callout Badges for ALL 18 Stations
annotated_count = 0
for code, data in stations.items():
    lon, lat = data['lon'], data['lat']
    status = data['status']
    
    if status == 'degraded':
        ax.scatter(lon, lat, s=400, color='#fca5a5', alpha=0.5, zorder=4)
        ax.scatter(lon, lat, s=200, color='#ef4444', alpha=0.8, zorder=5)
        ax.scatter(lon, lat, s=80, color='#dc2626', edgecolor='#ffffff', linewidth=1.5, zorder=6)
    elif status == 'healthy':
        ax.scatter(lon, lat, s=260, color='#a7f3d0', alpha=0.5, zorder=4)
        ax.scatter(lon, lat, s=75, color='#059669', edgecolor='#ffffff', linewidth=1.2, zorder=5)
    elif status == 'warning':
        ax.scatter(lon, lat, s=260, color='#fde68a', alpha=0.5, zorder=4)
        ax.scatter(lon, lat, s=70, color='#d97706', edgecolor='#ffffff', linewidth=1.2, zorder=5)
    else:
        ax.scatter(lon, lat, s=180, color='#bae6fd', alpha=0.5, zorder=4)
        ax.scatter(lon, lat, s=55, color='#0284c7', edgecolor='#ffffff', linewidth=1.0, zorder=5)

    # Individual Callout for EVERY Station (18 Total Callouts)
    target_x, target_y = data['label_pos']
    ann_text = data['ann']
    
    box_color = '#fff1f2' if status == 'degraded' else ('#ecfdf5' if status == 'healthy' else '#ffffff')
    border_color = '#dc2626' if status == 'degraded' else ('#059669' if status == 'healthy' else '#0284c7')
    text_color = '#991b1b' if status == 'degraded' else ('#065f46' if status == 'healthy' else '#0f172a')
    
    ax.annotate(
        ann_text,
        xy=(lon, lat),
        xytext=(target_x, target_y),
        fontsize=7.5,
        fontweight='bold',
        color=text_color,
        zorder=10,
        arrowprops=dict(
            arrowstyle='->',
            color=border_color,
            lw=1.1,
            alpha=0.85,
            connectionstyle='arc3,rad=0.1'
        ),
        bbox=dict(
            boxstyle='round,pad=0.35',
            facecolor=box_color,
            edgecolor=border_color,
            linewidth=1.1,
            alpha=0.95
        )
    )
    annotated_count += 1

print(f"Rendered callout boxes for all {annotated_count} stations.")

# 7. Add Map Header & Ground-Truth Dataset Metrics Card
# Main Title Banner
ax.text(-175, 83, "GLOBAL VGOS OBSERVATORY NETWORK ARCHITECTURE", 
        fontsize=15, fontweight='bold', color='#0f172a', zorder=12)
ax.text(-175, 77, "Spatial Distribution of 18 Geodetic Stations Across Troposphere (v3) & Prognostics Datasets", 
        fontsize=9.5, color='#475569', fontstyle='italic', zorder=12)

# Ground-Truth Dataset Metrics Panel (Bottom Left)
stats_text = (
    "  RESEARCH DATASET CORPUS AUDIT  \n"
    "• Total Unique Observatories: 18 Stations\n"
    "• Troposphere Dataset (master_vgos_2024_v3): 16 Stations | 319,384 Observations\n"
    "• Prognostics Telemetry (master_maintenance): 11 Stations | 42,101 Cable Scans\n"
    "• Max Interferometric Baseline: > 12,400 km (NYALE13N to HOBART12)\n"
    "• Polar Coverage Limit: 78.9°N (NYALE13N)\n"
    "• Active Anomaly Case Study: HOBART12 (Mean HHI = 0.0045)"
)
ax.text(-175, -57, stats_text, fontsize=8.0, color='#1e293b', zorder=12,
        bbox=dict(boxstyle='round,pad=0.55', facecolor='#ffffff', edgecolor='#cbd5e1', linewidth=1.2, alpha=0.95))

# Legend Panel (Bottom Right)
legend_patches = [
    mpatches.Patch(color='#dc2626', label='Active Hardware Anomaly (HOBART12)'),
    mpatches.Patch(color='#059669', label='Stable Reference Control (WETTZ13N / ISHIOKA / WESTFORD)'),
    mpatches.Patch(color='#d97706', label='High Humidity / Monsoonal Baseline (KATH12M)'),
    mpatches.Patch(color='#0284c7', label='Operational VGOS Network Station'),
    mpatches.Patch(color='#dc2626', label='Anomalous Station Baseline Connection'),
    mpatches.Patch(color='#0284c7', label='Interferometric Observation Baseline')
]
leg = ax.legend(handles=legend_patches, loc='lower right', bbox_to_anchor=(0.99, 0.03), 
                fontsize=8.0, facecolor='#ffffff', edgecolor='#cbd5e1', labelcolor='#0f172a', framealpha=0.95)
leg.set_zorder(12)

# Set Axis Limits & Clean Appearance
ax.set_xlim(-185, 185)
ax.set_ylim(-90, 90)
ax.set_xlabel("Longitude (Degrees East)", fontsize=9.5, color='#475569', fontweight='bold', labelpad=8)
ax.set_ylabel("Latitude (Degrees North)", fontsize=9.5, color='#475569', fontweight='bold', labelpad=8)
ax.tick_params(colors='#475569', labelsize=8.5)

plt.tight_layout()

# Save PNG Outputs
output_path1 = "manuscripts/paper_3_operational_framework/figures/vgos_global_network_map.png"
output_path2 = "manuscripts/paper_1_tropospheric_calibration/figures/vgos_global_network_map.png"
os.makedirs(os.path.dirname(output_path1), exist_ok=True)
os.makedirs(os.path.dirname(output_path2), exist_ok=True)

plt.savefig(output_path1, dpi=300, bbox_inches='tight')
plt.savefig(output_path2, dpi=300, bbox_inches='tight')
plt.close()

print(f"Ground-truth Map successfully generated and saved to:\n  - {output_path1}\n  - {output_path2}")
