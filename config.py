import os

# Project root directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# Data directories
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
GRAPH_DIR  = os.path.join(BASE_DIR, "graphs")
VRP_DIR    = os.path.join(BASE_DIR, "vrp")
CACHE_DIR  = os.path.join(BASE_DIR, "cache")

# Data files
DATA_2024_PATH = os.path.join(DATA_DIR, "all_data_2024_final_clean.parquet")
DATA_2025_PATH = os.path.join(DATA_DIR, "traffic_density_202501.csv")

# Model files
MODEL_M1_PATH = os.path.join(MODEL_DIR, "model_01_basic.cbm")
MODEL_M2_PATH = os.path.join(MODEL_DIR, "model_02_geo.cbm")
MODEL_M3_PATH = os.path.join(MODEL_DIR, "model_03_historical.cbm")
MODEL_M4_PATH = os.path.join(MODEL_DIR, "model_04_realtime.cbm")

# Feature files
FEAT_M1_PATH = os.path.join(MODEL_DIR, "features_01_baseline.json")
FEAT_M2_PATH = os.path.join(MODEL_DIR, "features_02_geo.json")
FEAT_M3_PATH = os.path.join(MODEL_DIR, "features_03_historical.json")
FEAT_M4_PATH = os.path.join(MODEL_DIR, "features_04_realtime.json")

# Metrics files
METRICS_M1_PATH = os.path.join(REPORT_DIR, "metrics_01_baseline.json")
METRICS_M2_PATH = os.path.join(REPORT_DIR, "metrics_02_geo.json")
METRICS_M3_PATH = os.path.join(REPORT_DIR, "metrics_03_historical.json")
METRICS_M4_PATH = os.path.join(REPORT_DIR, "metrics_04_realtime.json")
METRICS_2025_PATH = os.path.join(REPORT_DIR, "metrics_2025_jan.json")

# Graph and cache files
GRAPH_PATH    = os.path.join(GRAPH_DIR, "istanbul_drive.graphml")
GH_CACHE_PATH = os.path.join(VRP_DIR,   "edge_geohash_cache.pkl")

# Create directories if missing
for d in [DATA_DIR, MODEL_DIR, REPORT_DIR,
          GRAPH_DIR, VRP_DIR, CACHE_DIR]:
    os.makedirs(d, exist_ok=True)