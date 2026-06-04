import os
import gc
import pickle
import time
import warnings
import numpy as np
import pandas as pd
import osmnx as ox
import networkx as nx
import folium
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
from catboost import CatBoostRegressor
from meteostat import Hourly, Point
from datetime import datetime
warnings.filterwarnings("ignore")

from config import GRAPH_PATH, DATA_2024_PATH, DATA_2025_PATH, MODEL_M2_PATH, FEAT_M2_PATH, GH_CACHE_PATH, REPORT_DIR
from istanbul_constants import RUSH_HOURS
from utils import build_geo_features, build_feature_row, predict_batch, build_weights, ratio_to_color, load_json


# Segment parameters
START_COORD  = (41.0292, 28.7004)   # Esenyurt
END_COORD    = (41.0280, 29.0325)   # Uskudar
SCENARIO_DATE = "2025-01-10"
WEEKDAY       = 4
STATIC_SPEED  = 45.0


print("Loading graph...")
t0 = time.time()
if not os.path.exists(GRAPH_PATH):
    print("Graph not found, downloading...")
    G = ox.graph_from_place("Istanbul, Turkey", network_type="drive")
    ox.save_graphml(G, GRAPH_PATH)
else:
    G = ox.load_graphml(GRAPH_PATH)
print(f"Graph loaded ({time.time()-t0:.1f}s) | {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


print("Loading model...")
model_m2 = CatBoostRegressor()
model_m2.load_model(MODEL_M2_PATH)
features_m2 = load_json(FEAT_M2_PATH)["features"]
print(f"Model loaded | {len(features_m2)} features")


print("Loading metadata...")
df24 = pd.read_parquet(DATA_2024_PATH, columns=["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"])
geo_meta = (df24[["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"]]
            .drop_duplicates("GEOHASH")
            .set_index("GEOHASH"))
del df24
gc.collect()
print(f"Metadata loaded | {len(geo_meta):,} geohashes")


print("Loading edge cache...")
with open(GH_CACHE_PATH, "rb") as f:
    edge_gh_cache = pickle.load(f)
print(f"Cache loaded | {len(edge_gh_cache):,} edges")


print("Building geographic features...")
geo_features = build_geo_features(geo_meta.index)
known_ghs = list(geo_meta.index)

orig_node = int(ox.nearest_nodes(G, START_COORD[1], START_COORD[0]))
dest_node = int(ox.nearest_nodes(G, END_COORD[1], END_COORD[0]))
print(f"Origin node      : {orig_node}")
print(f"Destination node : {dest_node}")


def get_hour_weather(date_str, hour):
    """Returns weather for a specific date and hour."""
    from istanbul_constants import TAKSIM
    try:
        dt = datetime(int(date_str[:4]), int(date_str[5:7]), int(date_str[8:10]), hour, 0)
        pt = Point(TAKSIM[0], TAKSIM[1])
        data = Hourly(pt, dt, dt).fetch()
        if not data.empty:
            t = data["temp"].iloc[0]
            p = data["prcp"].iloc[0]
            return (float(t) if not pd.isna(t) else 7.5,
                    float(p) if not pd.isna(p) else 0.0)
    except:
        pass
    return 7.5, 0.0


def run_hour(hour, is_weekend=0):
    """Runs M2 prediction and Dijkstra for a given hour."""
    avg_temp, prcp = get_hour_weather(SCENARIO_DATE, hour)
    print(f"Hour {hour:02d}: {avg_temp:.1f}C | {prcp:.1f}mm")

    pred = predict_batch(
        model_m2, features_m2, known_ghs,
        hour, SCENARIO_DATE, WEEKDAY, is_weekend,
        avg_temp, prcp, geo_meta, geo_features
    )

    build_weights(G, edge_gh_cache, pred, hour, STATIC_SPEED)

    path_m2 = nx.shortest_path(G, orig_node, dest_node, weight=f"tt_m2_{hour}")
    path_st = nx.shortest_path(G, orig_node, dest_node, weight="tt_static")

    def path_stats(path, weight_attr):
        t, d = 0, 0
        for i in range(len(path)-1):
            u, v = path[i], path[i+1]
            bk = min(G[u][v].keys(), key=lambda k: G[u][v][k].get(weight_attr, float("inf")))
            t += G[u][v][bk].get(weight_attr, 0)
            d += G[u][v][bk].get("length", 0)
        return t / 60, d / 1000

    t_m2, d_m2 = path_stats(path_m2, f"tt_m2_{hour}")
    t_st, d_st = path_stats(path_st, "tt_static")

    t_st_real = sum(
        G[path_st[i]][path_st[i+1]][
            min(G[path_st[i]][path_st[i+1]].keys(),
                key=lambda k: G[path_st[i]][path_st[i+1]][k].get("tt_static", float("inf")))
        ].get(f"tt_m2_{hour}", 0)
        for i in range(len(path_st)-1)
    ) / 60

    return path_m2, path_st, pred, t_m2, d_m2, t_st, d_st, t_st_real


print("\nRunning analysis for hour 08...")
path_08, path_st, pred_08, t08, d08, t_st, d_st, t_st_real_08 = run_hour(8)

print("\nRunning analysis for hour 23...")
path_23, _, pred_23, t23, d23, _, _, t_st_real_23 = run_hour(23)

print(f"SUMMARY - {SCENARIO_DATE} Friday | Esenyurt -> Uskudar")
print(f"  Hour 08 M2     : {t08:.1f} min | {d08:.1f} km")
print(f"  Hour 23 M2     : {t23:.1f} min | {d23:.1f} km")
print(f"  Static plan    : {t_st:.1f} min | {d_st:.1f} km")
print(f"  Static actual 08: {t_st_real_08:.1f} min (delay: {t_st_real_08-t_st:+.1f} min)")
print(f"  Static actual 23: {t_st_real_23:.1f} min (delay: {t_st_real_23-t_st:+.1f} min)")
print(f"  Routes identical (08 vs 23): {path_08 == path_23}")


def draw_comparison_map(path_m2, path_st, pred, hour, t_m2, d_m2, t_st, d_st, t_st_real):
    weight_m2 = f"tt_m2_{hour}"
    center = ((START_COORD[0] + END_COORD[0]) / 2, (START_COORD[1] + END_COORD[1]) / 2)
    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron")

    fb_r, fb_s = pred["__fallback__"]

    # M2 route - thick, traffic colored
    for i in range(len(path_m2)-1):
        u, v = path_m2[i], path_m2[i+1]
        bk = min(G[u][v].keys(), key=lambda k: G[u][v][k].get(weight_m2, float("inf")))
        ed = G[u][v][bk]
        gh = edge_gh_cache.get((u, v, bk), None)
        ratio = pred.get(gh, (fb_r, fb_s))[0]
        coords = ([(lat, lon) for lon, lat in ed["geometry"].coords]
                  if "geometry" in ed
                  else [(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])])
        folium.PolyLine(coords, color=ratio_to_color(ratio), weight=7, opacity=0.95,
                        tooltip=f"M2 | ratio={ratio:.2f}").add_to(m)

    # Static route - dashed, colored by M2 traffic
    for i in range(len(path_st)-1):
        u, v = path_st[i], path_st[i+1]
        bk = min(G[u][v].keys(), key=lambda k: G[u][v][k].get("tt_static", float("inf")))
        ed = G[u][v][bk]
        gh = edge_gh_cache.get((u, v, bk), None)
        ratio = pred.get(gh, (fb_r, fb_s))[0]
        coords = ([(lat, lon) for lon, lat in ed["geometry"].coords]
                  if "geometry" in ed
                  else [(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])])
        folium.PolyLine(coords, color=ratio_to_color(ratio), weight=4, opacity=0.8, dash_array="8 6",
                        tooltip=f"Static | M2 ratio={ratio:.2f}").add_to(m)

    folium.Marker(location=START_COORD, tooltip="<b>Esenyurt</b>",
                  icon=folium.Icon(color="green", icon="play", prefix="fa")).add_to(m)
    folium.Marker(location=END_COORD, tooltip="<b>Uskudar</b>",
                  icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)

    legend = f"""
    <div style="position:fixed;bottom:30px;left:20px;z-index:1000;background:white;padding:14px 18px;
         border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,0.15);font-family:Arial;font-size:12px;">
    <b>M2 vs Static - Hour {hour:02d}:00</b><br>
    <small>{SCENARIO_DATE} Friday</small><br><br>
    <b>━━ M2:</b> {t_m2:.1f} min | {d_m2:.1f} km<br>
    <b>╌╌ Static plan:</b> {t_st:.1f} min<br>
    <b>╌╌ Static actual:</b> {t_st_real:.1f} min ({t_st_real-t_st:+.1f} min)<br><br>
    <span style="color:#DC2626;">━━</span> Highly congested<br>
    <span style="color:#F97316;">━━</span> Congested<br>
    <span style="color:#EAB308;">━━</span> Moderate<br>
    <span style="color:#16A34A;">━━</span> Free flow
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))
    return m


print("\nGenerating map for hour 08...")
map_08 = draw_comparison_map(path_08, path_st, pred_08, 8, t08, d08, t_st, d_st, t_st_real_08)
map_08.save(os.path.join(REPORT_DIR, "segment_08.html"))
print(f"Saved: {os.path.join(REPORT_DIR, 'segment_08.html')}")

print("\nGenerating map for hour 23...")
map_23 = draw_comparison_map(path_23, path_st, pred_23, 23, t23, d23, t_st, d_st, t_st_real_23)
map_23.save(os.path.join(REPORT_DIR, "segment_23.html"))
print(f"Saved: {os.path.join(REPORT_DIR, 'segment_23.html')}")


print("\nLoading 2025 data for validation...")
df25 = pd.read_csv(DATA_2025_PATH)
df25["DATE_TIME"] = pd.to_datetime(df25["DATE_TIME"])
df24_sl = pd.read_parquet(DATA_2024_PATH, columns=["GEOHASH", "SPEED_LIMIT"]).drop_duplicates("GEOHASH")

# Collect geohashes along the route
route_ghs = {}
for i in range(len(path_08)-1):
    u, v = path_08[i], path_08[i+1]
    bk = min(G[u][v].keys(), key=lambda k: G[u][v][k].get("tt_m2_8", float("inf")))
    gh = edge_gh_cache.get((u, v, bk), None)
    if gh and gh in pred_08:
        route_ghs[gh] = pred_08[gh][0]

print(f"Number of geohashes on route: {len(route_ghs)}")

# Prediction for hour 12
avg_temp_12, prcp_12 = get_hour_weather(SCENARIO_DATE, 12)
pred_12 = predict_batch(model_m2, features_m2, known_ghs, 12, SCENARIO_DATE, WEEKDAY, 0,
                        avg_temp_12, prcp_12, geo_meta, geo_features)

preds_by_hour = {8: pred_08, 12: pred_12, 23: pred_23}

# Match predictions with real data
results = {}
for hour, pred_h in preds_by_hour.items():
    df_h = (df25[(df25["DATE_TIME"].dt.strftime("%Y-%m-%d") == SCENARIO_DATE) &
                 (df25["DATE_TIME"].dt.hour == hour)]
            .merge(df24_sl, on="GEOHASH", how="left"))
    df_h["RATIO_REAL"] = df_h["AVERAGE_SPEED"] / df_h["SPEED_LIMIT"]

    real_vals, pred_vals = [], []
    for gh in route_ghs:
        row = df_h[df_h["GEOHASH"] == gh]
        if len(row) == 0:
            continue
        rr = float(row["RATIO_REAL"].values[0])
        if pd.isna(rr) or rr <= 0:
            continue
        fb_r, fb_s = pred_h["__fallback__"]
        real_vals.append(rr)
        pred_vals.append(pred_h.get(gh, (fb_r, fb_s))[0])

    if not real_vals:
        continue

    real_arr = np.array(real_vals)
    pred_arr = np.array(pred_vals)
    mae = float(np.mean(np.abs(pred_arr - real_arr)))
    bias = float(np.mean(pred_arr - real_arr))
    denom = np.sum((real_arr - np.mean(real_arr))**2)
    r2 = float(1 - np.sum((pred_arr - real_arr)**2) / denom if denom > 0 else 0)
    results[hour] = {"real": real_arr, "pred": pred_arr, "mae": mae, "bias": bias, "r2": r2}
    print(f"Hour {hour:02d}: n={len(real_vals)} | MAE={mae:.3f} | R2={r2:.3f}")


# Scatter plot
colors_h = {8: "#DC2626", 12: "#F97316", 23: "#2563EB"}
labels_h = {8: "08:00 - Rush Hour", 12: "12:00 - Noon", 23: "23:00 - Night"}

fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
if len(results) == 1:
    axes = [axes]

fig.suptitle("M2 Model - Actual vs Prediction on Route Geohashes\n"
             f"{SCENARIO_DATE} | Esenyurt -> Uskudar",
             fontsize=13, fontweight="bold")

for ax, (hour, res) in zip(axes, results.items()):
    lim_min = min(res["real"].min(), res["pred"].min()) - 0.05
    lim_max = max(res["real"].max(), res["pred"].max()) + 0.05

    ax.scatter(res["real"], res["pred"], color=colors_h[hour], alpha=0.7, s=80,
               edgecolors="white", linewidth=0.5)
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.5, alpha=0.5)
    ax.set_xlabel("Actual Ratio (2025)", fontsize=11)
    ax.set_ylabel("M2 Predicted Ratio", fontsize=11)
    ax.set_title(labels_h[hour], fontsize=12, fontweight="bold")
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.95,
            f"n = {len(res['real'])}\nMAE = {res['mae']:.3f}\nBias = {res['bias']:+.3f}\nR2 = {res['r2']:.3f}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "scatter_segment_actual_vs_pred.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {os.path.join(REPORT_DIR, 'scatter_segment_actual_vs_pred.png')}")