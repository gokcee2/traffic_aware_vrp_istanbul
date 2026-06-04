import json
import geohash2
import numpy as np
import pandas as pd
import networkx as nx
from math import radians, sin, cos, sqrt, atan2
from catboost import CatBoostRegressor
from sklearn.metrics import (mean_absolute_error,
                              mean_squared_error,
                              r2_score)

from istanbul_constants import (
    TAKSIM, KADIKOY, BOGAZICI_N, BOGAZICI_S,
    ASIAN_SIDE_LON_THRESHOLD, DIST_RING_BINS,
    DIST_RING_LABELS, RUSH_HOURS
)


# ── Distance ────────────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians,
                                  [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

haversine_vec = np.vectorize(haversine)


# ── Geographic feature table ───────────────────────────────────

def build_geo_features(geo_meta_index):
    geo_coords = {gh: geohash2.decode(gh)
                  for gh in geo_meta_index}
    geo_df = pd.DataFrame.from_dict(
        geo_coords, orient="index",
        columns=["LATITUDE", "LONGITUDE"]
    )
    geo_df.index.name = "GEOHASH"
    geo_df = geo_df.reset_index()
    geo_df[["LATITUDE", "LONGITUDE"]] = \
        geo_df[["LATITUDE", "LONGITUDE"]].astype(float)

    lats = geo_df["LATITUDE"].values
    lons = geo_df["LONGITUDE"].values

    geo_df["DIST_TO_CENTER"]    = haversine_vec(
        lats, lons, TAKSIM[0],     TAKSIM[1])
    geo_df["DIST_TO_KADIKOY"]   = haversine_vec(
        lats, lons, KADIKOY[0],    KADIKOY[1])
    geo_df["DIST_TO_BOSPHORUS"] = np.minimum(
        haversine_vec(lats, lons, BOGAZICI_N[0], BOGAZICI_N[1]),
        haversine_vec(lats, lons, BOGAZICI_S[0], BOGAZICI_S[1])
    )
    geo_df["IS_ASIAN_SIDE"] = (
        geo_df["LONGITUDE"] > ASIAN_SIDE_LON_THRESHOLD
    ).astype(np.int8)
    geo_df["DIST_RING"] = pd.cut(
        geo_df["DIST_TO_CENTER"],
        bins=DIST_RING_BINS,
        labels=DIST_RING_LABELS
    ).astype(np.int8)

    return geo_df.set_index("GEOHASH")


def merge_geo_features(df, geo_features_df):
    cols = ["LATITUDE", "LONGITUDE", "DIST_TO_CENTER",
            "DIST_TO_KADIKOY", "DIST_TO_BOSPHORUS",
            "IS_ASIAN_SIDE", "DIST_RING"]
    df = df.drop(columns=[c for c in cols if c in df.columns],
                 errors="ignore")
    return df.merge(geo_features_df.reset_index(),
                    on="GEOHASH", how="left")


# ── Model ─────────────────────────────────────────────────────

def make_model():
    return CatBoostRegressor(
        iterations=2000,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=42,
        verbose=200,
        early_stopping_rounds=200
    )


def evaluate(name, y_true, y_pred, speed_limit, true_speed):
    rmse_r = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae_r  = float(mean_absolute_error(y_true, y_pred))
    r2_r   = float(r2_score(y_true, y_pred))

    pred_spd = y_pred * speed_limit
    rmse_k   = float(np.sqrt(mean_squared_error(true_speed, pred_spd)))
    mae_k    = float(mean_absolute_error(true_speed, pred_spd))
    r2_k     = float(r2_score(true_speed, pred_spd))

    return dict(r2_ratio=r2_r,   rmse_ratio=rmse_r, mae_ratio=mae_r,
                r2_kmh=r2_k,     rmse_kmh=rmse_k,   mae_kmh=mae_k)


# ── JSON ──────────────────────────────────────────────────────

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ── VRP — Color ───────────────────────────────────────────────

def ratio_to_color(ratio):
    if ratio < 0.30:   return "#DC2626"
    elif ratio < 0.50: return "#F97316"
    elif ratio < 0.70: return "#EAB308"
    else:              return "#16A34A"


# ── VRP — Feature and prediction ───────────────────────────────────

def build_feature_row(gh, hour, scenario_date, weekday,
                      is_weekend, avg_temp, prcp,
                      geo_meta, geo_features):
    dt = pd.Timestamp(f"{scenario_date} {hour:02d}:00:00")

    rt = int(geo_meta.loc[gh, "ROAD_TYPE"]) \
        if gh in geo_meta.index else 6
    sl = float(geo_meta.loc[gh, "SPEED_LIMIT"]) \
        if gh in geo_meta.index else 50.0

    if gh in geo_features.index:
        g    = geo_features.loc[gh]
        lat  = float(g["LATITUDE"])
        lon  = float(g["LONGITUDE"])
        d_c  = float(g["DIST_TO_CENTER"])
        d_k  = float(g["DIST_TO_KADIKOY"])
        d_b  = float(g["DIST_TO_BOSPHORUS"])
        asia = int(g["IS_ASIAN_SIDE"])
        ring = int(g["DIST_RING"])
    else:
        lat, lon      = 41.02, 28.97
        d_c, d_k, d_b = 15.0, 15.0, 5.0
        asia, ring    = 0, 2

    return {
        "GEOHASH":           gh,
        "HOUR":              hour,
        "MONTH":             dt.month,
        "WEEKDAY":           weekday,
        "IS_WEEKEND":        is_weekend,
        "IS_HOLIDAY":        0,
        "DAY_OF_YEAR":       dt.dayofyear,
        "IS_RUSH_HOUR":      int(hour in RUSH_HOURS),
        "HOUR_SIN":          np.sin(2*np.pi*hour/24),
        "HOUR_COS":          np.cos(2*np.pi*hour/24),
        "MONTH_SIN":         np.sin(2*np.pi*dt.month/12),
        "MONTH_COS":         np.cos(2*np.pi*dt.month/12),
        "AVG_TEMP":          avg_temp,
        "PRECIPITATION":     prcp,
        "ROAD_TYPE":         rt,
        "SPEED_LIMIT":       sl,
        "LATITUDE":          lat,
        "LONGITUDE":         lon,
        "DIST_TO_CENTER":    d_c,
        "DIST_TO_KADIKOY":   d_k,
        "DIST_TO_BOSPHORUS": d_b,
        "IS_ASIAN_SIDE":     asia,
        "DIST_RING":         ring,
    }


def predict_batch(model, features_list, known_ghs,
                  hour, scenario_date, weekday, is_weekend,
                  avg_temp, prcp, geo_meta, geo_features):
    rows = [
        build_feature_row(
            gh, hour, scenario_date, weekday,
            is_weekend, avg_temp, prcp,
            geo_meta, geo_features
        )
        for gh in known_ghs
    ]
    df_feat = pd.DataFrame(rows)
    ratios  = np.clip(
        model.predict(df_feat[features_list]), 0.05, 2.0)
    speeds  = ratios * df_feat["SPEED_LIMIT"].values
    fb_r    = float(np.median(ratios))
    fb_s    = float(np.median(speeds))

    pred = {gh: (float(r), float(s))
            for gh, r, s in zip(known_ghs, ratios, speeds)}
    pred["__fallback__"] = (fb_r, fb_s)
    return pred


# ── VRP — Graph weights ────────────────────────────────────

def build_weights(G, edge_gh_cache, pred_dict,
                  hour, static_speed=45.0):
    static_ms  = static_speed / 3.6
    fb_r, fb_s = pred_dict["__fallback__"]
    w_m2, w_st = {}, {}

    for (u, v, k), gh in edge_gh_cache.items():
        length_m = G[u][v][k].get("length", 50.0)
        _, spd   = pred_dict.get(gh, (fb_r, fb_s))
        spd      = max(spd, 5.0)
        w_m2[(u, v, k)] = length_m / (spd / 3.6)
        w_st[(u, v, k)] = length_m / static_ms

    nx.set_edge_attributes(G, w_m2, name=f"tt_m2_{hour}")
    nx.set_edge_attributes(G, w_st, name="tt_static")