import os
import gc
import time
import pickle
import warnings
import geohash2
import numpy as np
import pandas as pd
import osmnx as ox
import networkx as nx
from collections import Counter
from catboost import CatBoostRegressor
from meteostat import Hourly, Point
from datetime import datetime
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
warnings.filterwarnings("ignore")

from config import GRAPH_PATH, DATA_2024_PATH, MODEL_M2_PATH, FEAT_M2_PATH, GH_CACHE_PATH, REPORT_DIR
from istanbul_constants import RUSH_HOURS
from utils import build_geo_features, predict_batch, build_weights, load_json, save_json, haversine


# VRP parameters
SERVICE_TIME  = 900
TIME_START    = 0
TIME_END      = 36000
MAX_ROUTE_SEC = 480 * 60
N_VEHICLES    = 2
SEARCH_TIME   = 60
STATIC_SPEED  = 45.0

SCENARIO_DATE  = "2025-01-10"
SCENARIO_HOURS = [8, 12, 23]
WEEKDAY        = 4


# Points (1 depot + 5 customer points)
POINTS = [
    {"id": 0, "name": "DEPOT - Atasehir",
     "lat": 40.9820, "lon": 29.1270, "is_depot": True},
    {"id": 1, "name": "Besiktas",
     "lat": 41.0430, "lon": 29.0050, "is_depot": False},
    {"id": 2, "name": "Fatih",
     "lat": 41.0180, "lon": 28.9500, "is_depot": False},
    {"id": 3, "name": "Sariyer",
     "lat": 41.1672, "lon": 29.0195, "is_depot": False},
    {"id": 4, "name": "Kadikoy",
     "lat": 40.9906, "lon": 29.0239, "is_depot": False},
    {"id": 5, "name": "Pendik",
     "lat": 40.8760, "lon": 29.2320, "is_depot": False},
]

n = len(POINTS)
print(f"Total points: {n} (1 depot + {n-1} customer points)")


# Load graph
print("Loading graph...")
t0 = time.time()
if not os.path.exists(GRAPH_PATH):
    print("Graph not found, downloading...")
    G = ox.graph_from_place("Istanbul, Turkey", network_type="drive")
    ox.save_graphml(G, GRAPH_PATH)
else:
    G = ox.load_graphml(GRAPH_PATH)
print(f"Graph loaded ({time.time()-t0:.1f}s) | {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")


# Node matching
print("\nNode matching...")
for p in POINTS:
    p["osm_node"] = int(ox.nearest_nodes(G, p["lon"], p["lat"]))
    p["geohash"] = geohash2.encode(p["lat"], p["lon"], precision=6)

dupl = {k: v for k, v in Counter(p["osm_node"] for p in POINTS).items() if v > 1}
if dupl:
    print(f"Duplicate nodes: {dupl}")
else:
    print("No duplicate nodes.")


# Load model
print("\nLoading model...")
model_m2 = CatBoostRegressor()
model_m2.load_model(MODEL_M2_PATH)
features_m2 = load_json(FEAT_M2_PATH)["features"]
print(f"Model loaded | {len(features_m2)} features")


# Load metadata
print("\nLoading metadata...")
df24 = pd.read_parquet(DATA_2024_PATH, columns=["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"])
geo_meta = (df24[["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"]]
            .drop_duplicates("GEOHASH")
            .set_index("GEOHASH"))
del df24
gc.collect()
print(f"Metadata loaded | {len(geo_meta):,} geohashes")


# Geographic features
print("\nGeographic features...")
geo_features = build_geo_features(geo_meta.index)
known_ghs = list(geo_meta.index)
print(f"Geographic features ready | {len(geo_features):,} geohashes")


# Edge cache
if os.path.exists(GH_CACHE_PATH):
    print("\nLoading edge cache...")
    with open(GH_CACHE_PATH, "rb") as f:
        edge_gh_cache = pickle.load(f)
    print(f"Cache loaded | {len(edge_gh_cache):,} edges")
else:
    print("\nCreating edge cache...")
    from tqdm import tqdm
    edge_gh_cache = {}
    for u, v, k, data in tqdm(G.edges(keys=True, data=True)):
        if "geometry" in data:
            coords = list(data["geometry"].coords)
            mid = coords[len(coords) // 2]
            lon, lat = mid[0], mid[1]
        else:
            lat = (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2
            lon = (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2
        edge_gh_cache[(u, v, k)] = geohash2.encode(lat, lon, precision=6)
    os.makedirs(os.path.dirname(GH_CACHE_PATH), exist_ok=True)
    with open(GH_CACHE_PATH, "wb") as f:
        pickle.dump(edge_gh_cache, f)
    print(f"Cache saved | {len(edge_gh_cache):,} edges")


def get_hour_weather(date_str, hour):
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


def build_matrix(weight_attr):
    matrix = np.zeros((n, n), dtype=np.float64)
    fb = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            try:
                matrix[i, j] = nx.shortest_path_length(
                    G,
                    POINTS[i]["osm_node"],
                    POINTS[j]["osm_node"],
                    weight=weight_attr)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                fb += 1
                d_km = haversine(
                    POINTS[i]["lat"], POINTS[i]["lon"],
                    POINTS[j]["lat"], POINTS[j]["lon"])
                matrix[i, j] = (d_km * 1000 / (STATIC_SPEED / 3.6))
    if fb:
        print(f"  Fallback used for {fb} pairs")
    return np.round(matrix).astype(np.int32)



print(f"MATRIX CALCULATION - {SCENARIO_DATE}")

matrices = {}
for hour in SCENARIO_HOURS:
    print(f"Hour {hour:02d}:00...", end=" ", flush=True)
    t0 = time.time()

    avg_temp, prcp = get_hour_weather(SCENARIO_DATE, hour)
    pred = predict_batch(
        model_m2, features_m2, known_ghs,
        hour, SCENARIO_DATE, WEEKDAY, 0,
        avg_temp, prcp, geo_meta, geo_features
    )
    build_weights(G, edge_gh_cache, pred, hour, STATIC_SPEED)

    matrices[("M2", hour)] = build_matrix(f"tt_m2_{hour}")
    matrices[("static", hour)] = build_matrix("tt_static")

    off = matrices[("M2", hour)]
    off = off[off > 0]
    print(f"{time.time()-t0:.0f}s | M2 median={np.median(off)/60:.1f}min")

print(f"\nTotal matrices: {len(matrices)}")


# Time windows
TIME_WINDOWS = {
    0: (0,     TIME_END),
    4: (1800,  3600),       # Kadikoy   09:30-10:00
    1: (3600,  7200),       # Besiktas  10:00-11:00
    2: (3600,  7200),       # Fatih     10:00-11:00
    3: (7200,  10800),      # Sariyer   11:00-12:00
    5: (7200,  10800),      # Pendik    11:00-12:00
}
tw_list = [TIME_WINDOWS[p["id"]] for p in POINTS]

print("\nTime windows:")
for p in POINTS:
    s, e = TIME_WINDOWS[p["id"]]
    ws = f"{9+s//3600:02d}:{(s%3600)//60:02d}"
    we = f"{9+e//3600:02d}:{(e%3600)//60:02d}"
    print(f"  {p['id']}. {p['name']:20s} -> {ws}-{we}")


def solve_vrp_soft(matrix, n_vehicles=N_VEHICLES, search_sec=SEARCH_TIME):
    """Soft time windows: all points visited, delays penalized."""
    manager = pywrapcp.RoutingIndexManager(n, n_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(fi, ti):
        fn = manager.IndexToNode(fi)
        tn = manager.IndexToNode(ti)
        svc = SERVICE_TIME if fn != 0 else 0
        return int(matrix[fn][tn]) + svc

    transit_idx = routing.RegisterTransitCallback(time_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)
    routing.AddDimension(transit_idx, TIME_END, TIME_END, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    time_dim.SetGlobalSpanCostCoefficient(100)

    for v in range(n_vehicles):
        time_dim.CumulVar(routing.Start(v)).SetRange(TIME_START, TIME_START)
        time_dim.CumulVar(routing.End(v)).SetRange(TIME_START, TIME_END + 3600)

    for i in range(1, n):
        idx = manager.NodeToIndex(i)
        time_dim.CumulVar(idx).SetMin(TIME_START)
        time_dim.SetCumulVarSoftUpperBound(idx, TIME_END, 100)

    routing.AddDimension(transit_idx, 0, MAX_ROUTE_SEC, True, "MaxRoute")

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = search_sec
    params.log_search = False

    solution = routing.SolveWithParameters(params)
    if not solution:
        return None

    routes, total_t, n_viol = [], 0, 0

    for v in range(n_vehicles):
        idx = routing.Start(v)
        stops = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            t = solution.Value(time_dim.CumulVar(idx))
            h = 9 + t // 3600
            mm = (t % 3600) // 60
            stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
            idx = solution.Value(routing.NextVar(idx))
        node = manager.IndexToNode(idx)
        t = solution.Value(time_dim.CumulVar(idx))
        h = 9 + t // 3600
        mm = (t % 3600) // 60
        stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
        dur = (stops[-1]["arrival_s"] - stops[0]["arrival_s"] if len(stops) > 2 else 0)
        routes.append({
            "vehicle_id": v,
            "stops": stops,
            "n_stops": len(stops) - 2,
            "duration_m": round(dur / 60, 1)
        })
        total_t += dur

    for i in range(1, n):
        idx = manager.NodeToIndex(i)
        if solution.Value(time_dim.CumulVar(idx)) > TIME_END:
            n_viol += 1

    return {"routes": routes, "total_m": round(total_t / 60, 1), "n_violations": n_viol}


def solve_vrp_hard(matrix, tw_list, n_vehicles=N_VEHICLES, search_sec=SEARCH_TIME):
    """Hard time windows: points that cannot be served on time are dropped."""
    manager = pywrapcp.RoutingIndexManager(n, n_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(fi, ti):
        fn = manager.IndexToNode(fi)
        tn = manager.IndexToNode(ti)
        svc = SERVICE_TIME if fn != 0 else 0
        return int(matrix[fn][tn]) + svc

    transit_idx = routing.RegisterTransitCallback(time_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)
    routing.AddDimension(transit_idx, TIME_END, TIME_END, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    for v in range(n_vehicles):
        time_dim.CumulVar(routing.Start(v)).SetRange(TIME_START, TIME_START)
        time_dim.CumulVar(routing.End(v)).SetRange(TIME_START, TIME_END + 3600)

    for i in range(1, n):
        s, e = tw_list[i]
        time_dim.CumulVar(manager.NodeToIndex(i)).SetRange(s, e)

    routing.AddDimension(transit_idx, 0, MAX_ROUTE_SEC, True, "MaxRoute")

    for i in range(1, n):
        routing.AddDisjunction([manager.NodeToIndex(i)], 10_000_000)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = search_sec
    params.log_search = False

    solution = routing.SolveWithParameters(params)
    if not solution:
        return None

    routes, visited = [], set()

    for v in range(n_vehicles):
        idx = routing.Start(v)
        stops = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            t = solution.Value(time_dim.CumulVar(idx))
            h = 9 + t // 3600
            mm = (t % 3600) // 60
            stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
            if node != 0:
                visited.add(node)
            idx = solution.Value(routing.NextVar(idx))
        node = manager.IndexToNode(idx)
        t = solution.Value(time_dim.CumulVar(idx))
        h = 9 + t // 3600
        mm = (t % 3600) // 60
        stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
        dur = (stops[-1]["arrival_s"] - stops[0]["arrival_s"] if len(stops) > 2 else 0)
        routes.append({
            "vehicle_id": v,
            "stops": stops,
            "n_stops": len(stops) - 2,
            "duration_m": round(dur / 60, 1)
        })

    dropped = [p["id"] for p in POINTS if not p["is_depot"] and p["id"] not in visited]
    return {
        "routes": routes,
        "n_served": len(visited),
        "n_dropped": len(dropped),
        "dropped": dropped,
        "total_m": round(sum(r["duration_m"] for r in routes), 1)
    }


print("\nVRP solvers defined.")


print(f"VRP SOLUTION - {n-1} customer points | {N_VEHICLES} vehicles | {SEARCH_TIME}s search time")

solutions = {}

for hour in SCENARIO_HOURS:
    mat_m2 = matrices[("M2", hour)]
    mat_st = matrices[("static", hour)]

    for model_name, matrix in [("M2", mat_m2), ("static", mat_st)]:
        for window in ["soft", "hard"]:
            key = (model_name, hour, window)
            print(f"  [{model_name:6s} | {hour:02d}:00 | {window}]", end=" ", flush=True)
            t0 = time.time()

            sol = (solve_vrp_hard(matrix, tw_list) if window == "hard" else solve_vrp_soft(matrix))
            elapsed = time.time() - t0

            if sol:
                solutions[key] = sol
                if window == "soft":
                    print(f"{elapsed:.1f}s | total={sol['total_m']:.0f}min | violations={sol['n_violations']}")
                else:
                    print(f"{elapsed:.1f}s | served={sol['n_served']}/{n-1} | dropped={sol['n_dropped']}")
            else:
                solutions[key] = None
                print(f"{elapsed:.1f}s | failed")



print("SUMMARY - SOFT WINDOW | M2 vs Static")

print(f"  {'Hour':>6} | {'M2 (min)':>10} | {'Static (min)':>12} | {'Diff (min)':>10} | {'Diff (%)':>9}")


for hour in SCENARIO_HOURS:
    sol_m2 = solutions.get(("M2", hour, "soft"))
    sol_st = solutions.get(("static", hour, "soft"))
    if sol_m2 and sol_st:
        diff = sol_m2["total_m"] - sol_st["total_m"]
        pct = diff / sol_st["total_m"] * 100
        print(f"  {hour:02d}:00  | {sol_m2['total_m']:>10.1f} | {sol_st['total_m']:>12.1f} | {diff:>+10.1f} | {pct:>+8.1f}%")