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
MAX_ROUTE_SEC  = 480 * 60
N_VEHICLES     = 3
SEARCH_TIME    = 120
STATIC_SPEED   = 45.0
ASIAN_SIDE_LON = ASIAN_SIDE_LON_THRESHOLD

SCENARIO_DATE  = "2025-01-10"
SCENARIO_HOURS = [8, 12, 23]
WEEKDAY        = 4


# Points (1 depot + 15 customer points)
POINTS = [
    {"id":  0, "name": "DEPOT - Atasehir",
     "lat": 40.9820, "lon": 29.1270, "is_depot": True},
    {"id":  1, "name": "Besiktas",
     "lat": 41.0430, "lon": 29.0050, "is_depot": False},
    {"id":  2, "name": "Fatih",
     "lat": 41.0180, "lon": 28.9500, "is_depot": False},
    {"id":  3, "name": "Sisli",
     "lat": 41.0600, "lon": 28.9870, "is_depot": False},
    {"id":  4, "name": "Eyupsultan",
     "lat": 41.0550, "lon": 28.9280, "is_depot": False},
    {"id":  5, "name": "Sariyer",
     "lat": 41.1672, "lon": 29.0195, "is_depot": False},
    {"id":  6, "name": "Bakirkoy",
     "lat": 40.9810, "lon": 28.8720, "is_depot": False},
    {"id":  7, "name": "Kucukcekmece",
     "lat": 41.0000, "lon": 28.7770, "is_depot": False},
    {"id":  8, "name": "Beylikduzu",
     "lat": 41.0020, "lon": 28.6350, "is_depot": False},
    {"id":  9, "name": "Kadikoy",
     "lat": 40.9906, "lon": 29.0239, "is_depot": False},
    {"id": 10, "name": "Uskudar",
     "lat": 41.0228, "lon": 29.0300, "is_depot": False},
    {"id": 11, "name": "Umraniye",
     "lat": 41.0160, "lon": 29.1170, "is_depot": False},
    {"id": 12, "name": "Bostanci",
     "lat": 40.9630, "lon": 29.0920, "is_depot": False},
    {"id": 13, "name": "Maltepe",
     "lat": 40.9350, "lon": 29.1300, "is_depot": False},
    {"id": 14, "name": "Kartal",
     "lat": 40.8920, "lon": 29.1860, "is_depot": False},
    {"id": 15, "name": "Pendik",
     "lat": 40.8760, "lon": 29.2320, "is_depot": False},
]

n = len(POINTS)
n_europe = sum(1 for p in POINTS if not p["is_depot"] and p["lon"] < ASIAN_SIDE_LON)
n_asia = sum(1 for p in POINTS if not p["is_depot"] and p["lon"] >= ASIAN_SIDE_LON)

print(f"Total points   : {n} (1 depot + {n-1} customer points)")
print(f"European side  : {n_europe} points")
print(f"Asian side     : {n_asia} points")


# Time windows
TIME_WINDOWS = {
    0:  (0,      TIME_END),
    9:  (900,    5400),    10: (1800,   6300),
    11: (2700,   7200),    12: (3600,   7200),
    1:  (3600,   9000),    2:  (3600,   9000),
    3:  (5400,   9000),    4:  (5400,  10800),
    5:  (7200,  12600),    6:  (3600,   9000),
    7:  (5400,  10800),    8:  (7200,  12600),
    13: (7200,  12600),    14: (9000,  14400),
    15: (9000,  14400),
}
tw_list = [TIME_WINDOWS[p["id"]] for p in POINTS]

print("\nTime windows:")
print(f"  {'ID':>3} | {'Name':20s} | {'Window':>15}")
for p in POINTS:
    if p["is_depot"]:
        continue
    s, e = TIME_WINDOWS[p["id"]]
    ws = f"{9+s//3600:02d}:{(s%3600)//60:02d}"
    we = f"{9+e//3600:02d}:{(e%3600)//60:02d}"
    print(f"  {p['id']:>3} | {p['name']:20s} | {ws}-{we}")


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
grand_t0 = time.time()

for hour in SCENARIO_HOURS:
    print(f"\nHour {hour:02d}:00...", end=" ", flush=True)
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

print(f"\nTotal time  : {(time.time()-grand_t0)/60:.1f} minutes")
print(f"Total matrices: {len(matrices)}")


def solve_vrp_soft(matrix, n_vehicles=N_VEHICLES, search_sec=SEARCH_TIME):
    """Soft time windows: all points visited, delays penalized."""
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


def check_reality(sol_st, hour):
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
for hour in SCENARIO_HOURS:
    sol_st = solutions.get(("static", hour, "soft"))
    if not sol_st:
        continue
    reality_results[hour] = check_reality(sol_st, hour)
    missed = [r for r in reality_results[hour] if r["missed"]]
    on_time = [r for r in reality_results[hour] if not r["missed"]]
    total_late = sum(r["late_by"] for r in missed)

    print(f"\n  Hour {hour:02d}:00 - On time: {len(on_time)}/{n-1} | Missed: {len(missed)}/{n-1} | Total delay: {total_late:.0f} min")
    print(f"  {'Vehicle':>5} | {'Point':20s} | {'Side':8s} | {'Arrival':>6} | {'Status':>8} | {'Delay':>8}")

    for r in reality_results[hour]:
        status = "LATE" if r["missed"] else "ON TIME"
        late = f"+{r['late_by']:.0f}min" if r["missed"] else "--"
        print(f"  {r['vehicle']:>5} | {r['name']:20s} | {r['side']:8s} | {r['arrival']:>6} | {status:>8} | {late:>8}")



print("SUMMARY - SOFT WINDOW | M2 vs Static")

print(f"  {'Hour':>6} | {'M2 (min)':>10} | {'Static (min)':>12} | {'Diff (min)':>10} | {'Diff (%)':>9}")


for hour in SCENARIO_HOURS:
    s_m2 = solutions.get(("M2", hour, "soft"))
    s_st = solutions.get(("static", hour, "soft"))
    if s_m2 and s_st:
        diff = s_m2["total_m"] - s_st["total_m"]
        pct = diff / s_st["total_m"] * 100
        print(f"  {hour:02d}:00  | {s_m2['total_m']:>10.1f} | {s_st['total_m']:>12.1f} | {diff:>+10.1f} | {pct:>+8.1f}%")



print("SUMMARY - HARD WINDOW | Service Quality")

print(f"  {'Hour':>6} | {'M2 Served':>10} | {'M2 Drop':>8} | {'Static Served':>12} | {'Static Drop':>10}")

for hour in SCENARIO_HOURS:
    s_m2 = solutions.get(("M2", hour, "hard"))
    s_st = solutions.get(("static", hour, "hard"))
    if s_m2 and s_st:
        print(f"  {hour:02d}:00  | {s_m2['n_served']:>10} | {s_m2['n_dropped']:>8} | {s_st['n_served']:>12} | {s_st['n_dropped']:>10}")