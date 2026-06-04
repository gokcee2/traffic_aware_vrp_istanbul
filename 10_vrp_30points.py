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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
from collections import Counter
from catboost import CatBoostRegressor
from meteostat import Hourly, Point
from datetime import datetime
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
warnings.filterwarnings("ignore")

from config import GRAPH_PATH, DATA_2024_PATH, MODEL_M2_PATH, FEAT_M2_PATH, GH_CACHE_PATH, REPORT_DIR
from istanbul_constants import ASIAN_SIDE_LON_THRESHOLD, RUSH_HOURS
from utils import build_geo_features, predict_batch, build_weights, load_json, haversine


# VRP parameters
SERVICE_TIME   = 900
TIME_START     = 0
TIME_END       = 36000
MAX_ROUTE_SEC  = 600 * 60
N_VEHICLES     = 3
SEARCH_TIME    = 120
STATIC_SPEED   = 45.0
ASIAN_SIDE_LON = ASIAN_SIDE_LON_THRESHOLD
SCENARIO_HOURS = [8, 12, 23]


# Two scenarios: same points and time windows, different dates
SCENARIOS = [
    {"date": "2025-01-10", "day": "Friday",
     "weekday": 4, "is_weekend": 0},
    {"date": "2025-01-11", "day": "Saturday",
     "weekday": 5, "is_weekend": 1},
]


# Points (1 depot + 30 customer points)
POINTS = [
    {"id":  0, "name": "DEPOT - Atasehir",
     "lat": 40.9820, "lon": 29.1270, "is_depot": True},
    {"id":  1, "name": "Besiktas",
     "lat": 41.0430, "lon": 29.0050, "is_depot": False},
    {"id":  2, "name": "Fatih",
     "lat": 41.0180, "lon": 28.9500, "is_depot": False},
    {"id":  3, "name": "Sisli",
     "lat": 41.0600, "lon": 28.9870, "is_depot": False},
    {"id":  4, "name": "Beyoglu",
     "lat": 41.0310, "lon": 28.9770, "is_depot": False},
    {"id":  5, "name": "Eyupsultan",
     "lat": 41.0550, "lon": 28.9280, "is_depot": False},
    {"id":  6, "name": "Gaziosmanpasa",
     "lat": 41.0660, "lon": 28.9120, "is_depot": False},
    {"id":  7, "name": "Sultangazi",
     "lat": 41.1050, "lon": 28.8680, "is_depot": False},
    {"id":  8, "name": "Sariyer",
     "lat": 41.1672, "lon": 29.0195, "is_depot": False},
    {"id":  9, "name": "Bakirkoy",
     "lat": 40.9810, "lon": 28.8720, "is_depot": False},
    {"id": 10, "name": "Zeytinburnu",
     "lat": 40.9960, "lon": 28.9010, "is_depot": False},
    {"id": 11, "name": "Gungoren",
     "lat": 41.0200, "lon": 28.8770, "is_depot": False},
    {"id": 12, "name": "Bagcilar",
     "lat": 41.0350, "lon": 28.8560, "is_depot": False},
    {"id": 13, "name": "Kucukcekmece",
     "lat": 41.0000, "lon": 28.7770, "is_depot": False},
    {"id": 14, "name": "Avcilar",
     "lat": 40.9780, "lon": 28.7220, "is_depot": False},
    {"id": 15, "name": "Esenyurt",
     "lat": 41.0330, "lon": 28.6730, "is_depot": False},
    {"id": 16, "name": "Beylikduzu",
     "lat": 41.0020, "lon": 28.6350, "is_depot": False},
    {"id": 17, "name": "Arnavutkoy",
     "lat": 41.1840, "lon": 28.7400, "is_depot": False},
    {"id": 18, "name": "Buyukcekmece",
     "lat": 41.0180, "lon": 28.5800, "is_depot": False},
    {"id": 19, "name": "Kadikoy",
     "lat": 40.9906, "lon": 29.0239, "is_depot": False},
    {"id": 20, "name": "Uskudar",
     "lat": 41.0228, "lon": 29.0300, "is_depot": False},
    {"id": 21, "name": "Umraniye",
     "lat": 41.0160, "lon": 29.1170, "is_depot": False},
    {"id": 22, "name": "Bostanci",
     "lat": 40.9630, "lon": 29.0920, "is_depot": False},
    {"id": 23, "name": "Maltepe",
     "lat": 40.9350, "lon": 29.1300, "is_depot": False},
    {"id": 24, "name": "Kartal",
     "lat": 40.8920, "lon": 29.1860, "is_depot": False},
    {"id": 25, "name": "Beykoz",
     "lat": 41.1220, "lon": 29.0980, "is_depot": False},
    {"id": 26, "name": "Cekmekoy",
     "lat": 41.0340, "lon": 29.1810, "is_depot": False},
    {"id": 27, "name": "Sancaktepe",
     "lat": 41.0010, "lon": 29.2320, "is_depot": False},
    {"id": 28, "name": "Sultanbeyli",
     "lat": 40.9620, "lon": 29.2650, "is_depot": False},
    {"id": 29, "name": "Pendik",
     "lat": 40.8760, "lon": 29.2320, "is_depot": False},
    {"id": 30, "name": "Tuzla",
     "lat": 40.8180, "lon": 29.2980, "is_depot": False},
]

n = len(POINTS)
print(f"Total points: {n} (1 depot + {n-1} customer points)")
for sc in SCENARIOS:
    print(f"Scenario      : {sc['date']} ({sc['day']})")


# Time windows (same for both days)
TIME_WINDOWS = {
    0:  (0,      TIME_END),
    19: (900,    7200),   20: (1800,   9000),
    21: (2700,  10800),   22: (3600,   7200),
    1:  (3600,   9000),    2: (3600,   9000),
    3:  (5400,   9000),    4: (3600,   9000),
    10: (3600,   9000),    9: (3600,   9000),
    11: (5400,  10800),   12: (5400,  10800),
    5:  (5400,  10800),    6: (5400,  10800),
    7:  (7200,  12600),    8: (7200,  12600),
    13: (7200,  12600),   14: (9000,  14400),
    15: (9000,  14400),   16: (10800, 16200),
    17: (10800, 16200),   18: (9000,  14400),
    23: (7200,  12600),   24: (9000,  14400),
    25: (9000,  14400),   26: (5400,  10800),
    27: (7200,  12600),   28: (9000,  14400),
    29: (10800, 16200),   30: (12600, 18000),
}
tw_list = [TIME_WINDOWS[p["id"]] for p in POINTS]


# Load graph
print("\nLoading graph...")
t0 = time.time()
if not os.path.exists(GRAPH_PATH):
    print("Graph not found, downloading...")
    G = ox.graph_from_place("Istanbul, Turkey", network_type="drive")
    ox.save_graphml(G, GRAPH_PATH)
else:
    G = ox.load_graphml(GRAPH_PATH)
print(f"Graph loaded ({time.time()-t0:.1f}s) | {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")


print("\nNode matching...")
for p in POINTS:
    p["osm_node"] = int(ox.nearest_nodes(G, p["lon"], p["lat"]))
    p["geohash"] = geohash2.encode(p["lat"], p["lon"], precision=6)
dupl = {k: v for k, v in Counter(p["osm_node"] for p in POINTS).items() if v > 1}
if dupl:
    print(f"Duplicate nodes: {dupl}")
else:
    print("No duplicate nodes.")


print("\nLoading model...")
model_m2 = CatBoostRegressor()
model_m2.load_model(MODEL_M2_PATH)
features_m2 = load_json(FEAT_M2_PATH)["features"]
print(f"Model loaded | {len(features_m2)} features")


print("\nLoading metadata...")
df24 = pd.read_parquet(DATA_2024_PATH, columns=["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"])
geo_meta = (df24[["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"]]
            .drop_duplicates("GEOHASH")
            .set_index("GEOHASH"))
del df24
gc.collect()
print(f"Metadata loaded | {len(geo_meta):,} geohashes")


print("\nGeographic features...")
geo_features = build_geo_features(geo_meta.index)
known_ghs = list(geo_meta.index)
print(f"Geographic features ready | {len(geo_features):,} geohashes")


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


print(f"MATRIX CALCULATION - 30 points")

matrices = {}
grand_t0 = time.time()

for sc in SCENARIOS:
    print(f"\n{sc['date']} ({sc['day']})")
    for hour in SCENARIO_HOURS:
        print(f"  Hour {hour:02d}:00...", end=" ", flush=True)
        t0 = time.time()

        avg_temp, prcp = get_hour_weather(sc["date"], hour)
        pred = predict_batch(
            model_m2, features_m2, known_ghs,
            hour, sc["date"],
            sc["weekday"], sc["is_weekend"],
            avg_temp, prcp, geo_meta, geo_features
        )
        build_weights(G, edge_gh_cache, pred, hour, STATIC_SPEED)

        matrices[(sc["date"], "M2", hour)] = build_matrix(f"tt_m2_{hour}")
        matrices[(sc["date"], "static", hour)] = build_matrix("tt_static")

        off = matrices[(sc["date"], "M2", hour)]
        off = off[off > 0]
        print(f"{time.time()-t0:.0f}s | M2 median={np.median(off)/60:.1f}min")

print(f"\nTotal time  : {(time.time()-grand_t0)/60:.1f} minutes")
print(f"Total matrices: {len(matrices)}")


def solve_vrp_soft(matrix, n_vehicles=N_VEHICLES, search_sec=SEARCH_TIME):
    n_loc = len(matrix)
    manager = pywrapcp.RoutingIndexManager(n_loc, n_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(fi, ti):
        fn = manager.IndexToNode(fi)
        tn = manager.IndexToNode(ti)
        return int(matrix[fn][tn]) + (SERVICE_TIME if fn != 0 else 0)

    transit_idx = routing.RegisterTransitCallback(time_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)
    routing.AddDimension(transit_idx, TIME_END, TIME_END, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    time_dim.SetGlobalSpanCostCoefficient(100)

    for v in range(n_vehicles):
        time_dim.CumulVar(routing.Start(v)).SetRange(TIME_START, TIME_START)
        time_dim.CumulVar(routing.End(v)).SetRange(TIME_START, TIME_END + 3600)
    for i in range(1, n_loc):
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
            h, mm = 9 + t // 3600, (t % 3600) // 60
            stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
            idx = solution.Value(routing.NextVar(idx))
        node = manager.IndexToNode(idx)
        t = solution.Value(time_dim.CumulVar(idx))
        h, mm = 9 + t // 3600, (t % 3600) // 60
        stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
        dur = (stops[-1]["arrival_s"] - stops[0]["arrival_s"] if len(stops) > 2 else 0)
        routes.append({
            "vehicle_id": v,
            "stops": stops,
            "n_stops": len(stops) - 2,
            "duration_m": round(dur / 60, 1)
        })
        total_t += dur

    for i in range(1, n_loc):
        idx = manager.NodeToIndex(i)
        if solution.Value(time_dim.CumulVar(idx)) > TIME_END:
            n_viol += 1

    return {
        "routes": routes,
        "total_m": round(total_t / 60, 1),
        "n_violations": n_viol,
        "n_vehicles_used": sum(1 for r in routes if r["n_stops"] > 0)
    }


def solve_vrp_hard(matrix, tw_list, n_vehicles=N_VEHICLES, search_sec=SEARCH_TIME):
    """Hard time windows: points that cannot be served on time are dropped."""
    n_loc = len(matrix)
    manager = pywrapcp.RoutingIndexManager(n_loc, n_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(fi, ti):
        fn = manager.IndexToNode(fi)
        tn = manager.IndexToNode(ti)
        return int(matrix[fn][tn]) + (SERVICE_TIME if fn != 0 else 0)

    transit_idx = routing.RegisterTransitCallback(time_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)
    routing.AddDimension(transit_idx, TIME_END, TIME_END, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    for v in range(n_vehicles):
        time_dim.CumulVar(routing.Start(v)).SetRange(TIME_START, TIME_START)
        time_dim.CumulVar(routing.End(v)).SetRange(TIME_START, TIME_END + 3600)
    for i in range(1, n_loc):
        s, e = tw_list[i]
        time_dim.CumulVar(manager.NodeToIndex(i)).SetRange(s, e)

    routing.AddDimension(transit_idx, 0, MAX_ROUTE_SEC, True, "MaxRoute")

    for i in range(1, n_loc):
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
            h, mm = 9 + t // 3600, (t % 3600) // 60
            stops.append({"node": node, "arrival_s": t, "arrival": f"{h:02d}:{mm:02d}"})
            if node != 0:
                visited.add(node)
            idx = solution.Value(routing.NextVar(idx))
        node = manager.IndexToNode(idx)
        t = solution.Value(time_dim.CumulVar(idx))
        h, mm = 9 + t // 3600, (t % 3600) // 60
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

for sc in SCENARIOS:
    print(f"\n{sc['date']} ({sc['day']})")
    for hour in SCENARIO_HOURS:
        mat_m2 = matrices[(sc["date"], "M2", hour)]
        mat_st = matrices[(sc["date"], "static", hour)]
        for model_name, matrix in [("M2", mat_m2), ("static", mat_st)]:
            for window in ["soft", "hard"]:
                key = (sc["date"], model_name, hour, window)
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


def check_reality(sol_st, hour, date):
    """Simulates static plan under M2 traffic."""
    cost_weight = f"tt_m2_{hour}"
    results = []
    for route in sol_st["routes"]:
        if route["n_stops"] == 0:
            continue
        stops = [s["node"] for s in route["stops"]]
        curr_m2 = 0
        for i in range(len(stops) - 1):
            frm = POINTS[stops[i]]["osm_node"]
            to = POINTS[stops[i+1]]["osm_node"]
            try:
                path = nx.shortest_path(G, frm, to, weight="tt_static")
                seg = sum(
                    G[path[j]][path[j+1]][min(G[path[j]][path[j+1]].keys(),
                        key=lambda k: G[path[j]][path[j+1]][k].get("tt_static", float("inf")))].get(cost_weight, 0)
                    for j in range(len(path)-1)
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                d_km = haversine(
                    G.nodes[frm]["y"], G.nodes[frm]["x"],
                    G.nodes[to]["y"], G.nodes[to]["x"])
                seg = d_km * 1000 / (40.0 / 3.6)
            curr_m2 += seg
            to_idx = stops[i+1]
            if to_idx != 0:
                tw_e = TIME_WINDOWS[to_idx][1]
                h = 9 + int(curr_m2) // 3600
                mm = (int(curr_m2) % 3600) // 60
                results.append({
                    "node": to_idx,
                    "name": POINTS[to_idx]["name"],
                    "vehicle": route["vehicle_id"] + 1,
                    "side": ("Asian" if POINTS[to_idx]["lon"] >= ASIAN_SIDE_LON else "European"),
                    "arrival": f"{h:02d}:{mm:02d}",
                    "late_by": max(0, (curr_m2 - tw_e) / 60),
                    "missed": curr_m2 > tw_e
                })
                curr_m2 += SERVICE_TIME
    return results



print("DYNAMIC VALIDATION")


reality_results = {}

for sc in SCENARIOS:
    print(f"\n{sc['date']} ({sc['day']})")
    for hour in SCENARIO_HOURS:
        sol_st = solutions.get((sc["date"], "static", hour, "soft"))
        if not sol_st:
            continue
        res = check_reality(sol_st, hour, sc["date"])
        reality_results[(sc["date"], hour)] = res
        missed = [r for r in res if r["missed"]]
        on_time = [r for r in res if not r["missed"]]
        total_late = sum(r["late_by"] for r in missed)
        print(f"  Hour {hour:02d}:00 - On time: {len(on_time)}/{n-1} | Missed: {len(missed)}/{n-1} | Total delay: {total_late:.0f} min")


# Summary tables
for sc in SCENARIOS:

    print(f"SOFT WINDOW SUMMARY - {sc['date']} ({sc['day']})")
 
    print(f"  {'Hour':>6} | {'M2 (min)':>10} | {'Static (min)':>12} | {'Diff (min)':>10} | {'Diff (%)':>9}")

    for hour in SCENARIO_HOURS:
        s_m2 = solutions.get((sc["date"], "M2", hour, "soft"))
        s_st = solutions.get((sc["date"], "static", hour, "soft"))
        if s_m2 and s_st:
            diff = s_m2["total_m"] - s_st["total_m"]
            pct = diff / s_st["total_m"] * 100
            print(f"  {hour:02d}:00  | {s_m2['total_m']:>10.1f} | {s_st['total_m']:>12.1f} | {diff:>+10.1f} | {pct:>+8.1f}%")


# Weekday vs weekend comparison plot
fri_date = SCENARIOS[0]["date"]
sat_date = SCENARIOS[1]["date"]
fri_day  = SCENARIOS[0]["day"]
sat_day  = SCENARIOS[1]["day"]

hours = SCENARIO_HOURS
hour_labels = ["08:00", "12:00", "23:00"]
x = np.arange(len(hours))
width = 0.2

fri_m2 = [solutions[(fri_date, "M2", h, "soft")]["total_m"] for h in hours]
fri_st = [solutions[(fri_date, "static", h, "soft")]["total_m"] for h in hours]
sat_m2 = [solutions[(sat_date, "M2", h, "soft")]["total_m"] for h in hours]
sat_st = [solutions[(sat_date, "static", h, "soft")]["total_m"] for h in hours]

fri_diff = [m - s for m, s in zip(fri_m2, fri_st)]
sat_diff = [m - s for m, s in zip(sat_m2, sat_st)]
fri_pct = [d / s * 100 for d, s in zip(fri_diff, fri_st)]
sat_pct = [d / s * 100 for d, s in zip(sat_diff, sat_st)]

fri_late = [sum(r["late_by"] for r in reality_results.get((fri_date, h), []) if r["missed"]) for h in hours]
sat_late = [sum(r["late_by"] for r in reality_results.get((sat_date, h), []) if r["missed"]) for h in hours]
fri_missed = [len([r for r in reality_results.get((fri_date, h), []) if r["missed"]]) for h in hours]
sat_missed = [len([r for r in reality_results.get((sat_date, h), []) if r["missed"]]) for h in hours]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Weekday vs Weekend M2 Model Comparison\n"
    f"{fri_date} ({fri_day}) vs {sat_date} ({sat_day}) | 30 Points",
    fontsize=14, fontweight="bold"
)

# Plot 1: M2 weekday vs weekend
ax1 = axes[0, 0]
b1 = ax1.bar(x - width/2, fri_m2, width, label=f"M2 - {fri_day}", color="#2563EB", alpha=0.85, edgecolor="white")
b2 = ax1.bar(x + width/2, sat_m2, width, label=f"M2 - {sat_day}", color="#60A5FA", alpha=0.85, edgecolor="white")
for bar, val in list(zip(b1, fri_m2)) + list(zip(b2, sat_m2)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f"{val:.0f}",
             ha="center", va="bottom", fontsize=8, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(hour_labels)
ax1.set_ylabel("Total Route Time (min)")
ax1.set_title("M2 Model - Weekday vs Weekend", fontweight="bold")
ax1.legend(fontsize=9)
ax1.set_ylim(0, max(fri_m2) * 1.15)
ax1.grid(axis="y", alpha=0.3)
ax1.spines[["top", "right"]].set_visible(False)

# Plot 2: M2 - Static difference
ax2 = axes[0, 1]
b3 = ax2.bar(x - width/2, fri_diff, width, label=f"{fri_day} (Weekday)", color="#DC2626", alpha=0.85, edgecolor="white")
b4 = ax2.bar(x + width/2, sat_diff, width, label=f"{sat_day} (Weekend)", color="#FCA5A5", alpha=0.85, edgecolor="white")
for bar, pct in zip(b3, fri_pct):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{bar.get_height():.0f}\n({pct:+.1f}%)",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#DC2626")
for bar, pct in zip(b4, sat_pct):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{bar.get_height():.0f}\n({pct:+.1f}%)",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#B91C1C")
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels(hour_labels)
ax2.set_ylabel("M2 - Static Difference (min)")
ax2.set_title("M2 - Static Difference\nWeekday vs Weekend", fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(axis="y", alpha=0.3)
ax2.spines[["top", "right"]].set_visible(False)

# Plot 3: Dynamic validation delay
ax3 = axes[1, 0]
b5 = ax3.bar(x - width/2, fri_late, width, label=f"{fri_day} (Weekday)", color="#7C3AED", alpha=0.85, edgecolor="white")
b6 = ax3.bar(x + width/2, sat_late, width, label=f"{sat_day} (Weekend)", color="#C4B5FD", alpha=0.85, edgecolor="white")
for bar in list(b5) + list(b6):
    if bar.get_height() > 0:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f"{bar.get_height():.0f}",
                 ha="center", va="bottom", fontsize=8, fontweight="bold")
ax3.set_xticks(x)
ax3.set_xticklabels(hour_labels)
ax3.set_ylabel("Total Delay (min)")
ax3.set_title("Static Plan Actual Delay (Dynamic Validation)", fontweight="bold")
ax3.legend(fontsize=9)
ax3.grid(axis="y", alpha=0.3)
ax3.spines[["top", "right"]].set_visible(False)

# Plot 4: Missed points
ax4 = axes[1, 1]
b7 = ax4.bar(x - width/2, fri_missed, width, label=f"{fri_day} (Weekday)", color="#059669", alpha=0.85, edgecolor="white")
b8 = ax4.bar(x + width/2, sat_missed, width, label=f"{sat_day} (Weekend)", color="#6EE7B7", alpha=0.85, edgecolor="white")
for bar in list(b7) + list(b8):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f"{bar.get_height():.0f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold")
ax4.set_xticks(x)
ax4.set_xticklabels(hour_labels)
ax4.set_ylabel("Number of Missed Points")
ax4.set_title("Missed Points (Dynamic Validation)", fontweight="bold")
ax4.legend(fontsize=9)
ax4.set_ylim(0, max(max(fri_missed), max(sat_missed)) * 1.4 + 1)
ax4.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax4.grid(axis="y", alpha=0.3)
ax4.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "weekday_vs_weekend.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("\nSaved: weekday_vs_weekend.png")