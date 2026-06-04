import os
import gc
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import BallTree

from config import DATA_2024_PATH, MODEL_DIR, REPORT_DIR, METRICS_M3_PATH, FEAT_M3_PATH
from istanbul_constants import RUSH_HOURS, SPLIT_VAL_START, SPLIT_TEST_START
from utils import evaluate, make_model, build_geo_features, merge_geo_features, save_json

# Create directories if missing
for d in [MODEL_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# Target variable and M3 features (includes historical lags)
TARGET = "SPEED_RATIO"
LAG_COLS = ["LAG_168H", "LAG_336H", "MEAN_2W_SAMEHOUR"]

FEATURES_M3 = [
    "GEOHASH",
    "ROAD_TYPE", "SPEED_LIMIT",
    "HOUR_SIN", "HOUR_COS", "MONTH_SIN", "MONTH_COS",
    "WEEKDAY", "IS_WEEKEND", "IS_HOLIDAY",
    "DAY_OF_YEAR", "IS_RUSH_HOUR",
    "AVG_TEMP", "PRECIPITATION",
    "LAG_168H", "LAG_336H", "MEAN_2W_SAMEHOUR",
    "DIST_TO_CENTER", "DIST_TO_KADIKOY",
    "DIST_TO_BOSPHORUS", "IS_ASIAN_SIDE", "DIST_RING",
]

# Load data
df = pd.read_parquet(DATA_2024_PATH)
df["IS_RUSH_HOUR"] = df["HOUR"].isin(RUSH_HOURS).astype('int8')
df = df.sort_values(["GEOHASH", "DATETIME"]).reset_index(drop=True)

print(f"Shape          : {df.shape}")
print(f"Unique GEOHASH : {df['GEOHASH'].nunique()}")

# Geographic features
geo_features = build_geo_features(df["GEOHASH"].unique())
df = merge_geo_features(df, geo_features)

# Temporal split
train = df[df["DATETIME"] < SPLIT_VAL_START].copy()
val = df[(df["DATETIME"] >= SPLIT_VAL_START) & (df["DATETIME"] < SPLIT_TEST_START)].copy()
test = df[df["DATETIME"] >= SPLIT_TEST_START].copy()

print(f"Train : {len(train):,} ({len(train)/len(df):.1%})")
print(f"Val   : {len(val):,} ({len(val)/len(df):.1%})")
print(f"Test  : {len(test):,} ({len(test)/len(df):.1%})")


def add_historical_lags(data, lookup_df):
    """Adds weekly lag features (1 week and 2 weeks ago)."""
    lookup = lookup_df[["GEOHASH", "DATETIME", TARGET]].copy()
    out = data.copy()

    out["_DT"] = out["DATETIME"] - pd.Timedelta(hours=168)
    out = out.merge(
        lookup.rename(columns={"DATETIME": "_DT", TARGET: "LAG_168H"}),
        on=["GEOHASH", "_DT"], how="left"
    ).drop(columns=["_DT"])

    out["_DT"] = out["DATETIME"] - pd.Timedelta(hours=336)
    out = out.merge(
        lookup.rename(columns={"DATETIME": "_DT", TARGET: "LAG_336H"}),
        on=["GEOHASH", "_DT"], how="left"
    ).drop(columns=["_DT"])

    out["MEAN_2W_SAMEHOUR"] = out[["LAG_168H", "LAG_336H"]].mean(axis=1)
    return out


# Create lookup tables
train_lookup = train[["GEOHASH", "DATETIME", TARGET]]
val_lookup = pd.concat([
    train[["GEOHASH", "DATETIME", TARGET]],
    val[["GEOHASH", "DATETIME", TARGET]]
], ignore_index=True)
full_lookup = pd.concat([
    train[["GEOHASH", "DATETIME", TARGET]],
    val[["GEOHASH", "DATETIME", TARGET]],
    test[["GEOHASH", "DATETIME", TARGET]]
], ignore_index=True)

# Add lags
train_raw = add_historical_lags(train, train_lookup)
val_raw = add_historical_lags(val, val_lookup)
test_raw = add_historical_lags(test, full_lookup)

del train_lookup, val_lookup, full_lookup
gc.collect()

print("Lag NaN ratios (before fill):")
for name, d in [("Train", train_raw), ("Val", val_raw), ("Test", test_raw)]:
    print(f"  {name}: {d[LAG_COLS].isna().mean().round(3).to_dict()}")


def smart_fill(df_in, lag_cols, geo_hour_mean, hour_mean, global_median, fill_map=None):
    out = df_in.copy()
    out = out.merge(geo_hour_mean, on=["GEOHASH", "HOUR"], how="left")
    out = out.merge(hour_mean, on=["HOUR"], how="left")

    for col in lag_cols:
        out[col] = out[col].fillna(out["GEO_HOUR_MEAN"])

        if fill_map is not None:
            still_nan = out[col].isna()
            if still_nan.sum() > 0:
                neighbor_vals = pd.Series(
                    [fill_map.get((g, h), np.nan)
                     for g, h in zip(
                         out.loc[still_nan, "GEOHASH"],
                         out.loc[still_nan, "HOUR"])],
                    index=out.index[still_nan]
                )
                out.loc[still_nan, col] = neighbor_vals

        out[col] = out[col].fillna(out["HOUR_MEAN"])
        out[col] = out[col].fillna(global_median)

    out.drop(columns=["GEO_HOUR_MEAN", "HOUR_MEAN"], inplace=True)
    return out


# Calculate fill statistics from training data
geo_hour_mean = (train_raw.groupby(["GEOHASH", "HOUR"])[TARGET]
                 .mean().rename("GEO_HOUR_MEAN").reset_index())
hour_mean = (train_raw.groupby("HOUR")[TARGET]
             .mean().rename("HOUR_MEAN").reset_index())
global_median = float(train_raw[TARGET].median())

# Apply fill
train_h = smart_fill(train_raw, LAG_COLS, geo_hour_mean, hour_mean, global_median)
val_h = smart_fill(val_raw, LAG_COLS, geo_hour_mean, hour_mean, global_median)
test_h = smart_fill(test_raw, LAG_COLS, geo_hour_mean, hour_mean, global_median)

print("NaN check after fill:")
for name, d in [("Train", train_h), ("Val", val_h), ("Test", test_h)]:
    print(f"  {name}: {d[LAG_COLS].isna().sum().to_dict()}")

# Train M3 model
model_m3 = make_model()
model_m3.fit(
    train_h[FEATURES_M3], train_h[TARGET],
    eval_set=(val_h[FEATURES_M3], val_h[TARGET]),
    cat_features=["GEOHASH"],
    use_best_model=True
)

model_m3.save_model(os.path.join(MODEL_DIR, "model_03_historical.cbm"))
print("Model saved.")

# Predictions on validation and test sets
val_pred = model_m3.predict(val_h[FEATURES_M3])
test_pred = model_m3.predict(test_h[FEATURES_M3])

val_metrics = evaluate(
    "VAL  (Oct-Nov)",
    val_h[TARGET].values, val_pred,
    val_h["SPEED_LIMIT"].values,
    val_h["AVERAGE_SPEED"].values
)

test_metrics = evaluate(
    "TEST (Dec)",
    test_h[TARGET].values, test_pred,
    test_h["SPEED_LIMIT"].values,
    test_h["AVERAGE_SPEED"].values
)

# Spatial holdout test
geo_list = df[["GEOHASH"]].drop_duplicates().reset_index(drop=True)
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(geo_list, groups=geo_list["GEOHASH"]))

train_geos = set(geo_list.iloc[train_idx]["GEOHASH"])
test_geos = set(geo_list.iloc[test_idx]["GEOHASH"])

sp_all_train = df[df["GEOHASH"].isin(train_geos)].copy()
sp_test_df = df[df["GEOHASH"].isin(test_geos)].copy()

sp_tr = sp_all_train[sp_all_train["DATETIME"] < SPLIT_VAL_START].copy()
sp_vl = sp_all_train[(sp_all_train["DATETIME"] >= SPLIT_VAL_START) & (sp_all_train["DATETIME"] < SPLIT_TEST_START)].copy()

# Prepare lookup tables for spatial split
sp_tr_lookup = sp_tr[["GEOHASH", "DATETIME", TARGET]]
sp_trvl_lookup = pd.concat([
    sp_tr[["GEOHASH", "DATETIME", TARGET]],
    sp_vl[["GEOHASH", "DATETIME", TARGET]]
], ignore_index=True)
sp_all_lookup = sp_all_train[["GEOHASH", "DATETIME", TARGET]]

# Add lags for spatial split
sp_tr_raw = add_historical_lags(sp_tr, sp_tr_lookup)
sp_vl_raw = add_historical_lags(sp_vl, sp_trvl_lookup)
sp_te_raw = add_historical_lags(sp_test_df, sp_all_lookup)

del sp_tr_lookup, sp_trvl_lookup, sp_all_lookup
gc.collect()

# Calculate fill statistics from spatial training data
sp_geo_hour = (sp_tr_raw.groupby(["GEOHASH", "HOUR"])[TARGET]
               .mean().rename("GEO_HOUR_MEAN").reset_index())
sp_hour = (sp_tr_raw.groupby("HOUR")[TARGET]
           .mean().rename("HOUR_MEAN").reset_index())
sp_median = float(sp_tr_raw[TARGET].median())

# A) Standard fill
sp_tr_std = smart_fill(sp_tr_raw, LAG_COLS, sp_geo_hour, sp_hour, sp_median)
sp_vl_std = smart_fill(sp_vl_raw, LAG_COLS, sp_geo_hour, sp_hour, sp_median)
sp_te_std = smart_fill(sp_te_raw, LAG_COLS, sp_geo_hour, sp_hour, sp_median)

model_sp_std = make_model()
model_sp_std.fit(
    sp_tr_std[FEATURES_M3], sp_tr_std[TARGET],
    eval_set=(sp_vl_std[FEATURES_M3], sp_vl_std[TARGET]),
    cat_features=["GEOHASH"],
    use_best_model=True
)

sp_pred_std = model_sp_std.predict(sp_te_std[FEATURES_M3])
sp_metrics_std = evaluate(
    "SPATIAL HOLDOUT — Standard Fill",
    sp_te_std[TARGET].values, sp_pred_std,
    sp_te_std["SPEED_LIMIT"].values,
    sp_te_std["AVERAGE_SPEED"].values
)

del model_sp_std, sp_tr_std, sp_vl_std, sp_te_std, sp_pred_std
gc.collect()

# B) Neighbor fill (using 5 nearest known geohashes)
geo_df_known = geo_features[geo_features.index.isin(train_geos)].reset_index()
coords_rad = np.radians(geo_df_known[["LATITUDE", "LONGITUDE"]].values)
tree = BallTree(coords_rad, metric="haversine")

geo_hour_stats = (sp_tr_raw.groupby(["GEOHASH", "HOUR"])[TARGET]
                  .mean().reset_index()
                  .rename(columns={TARGET: "NEIGHBOR_MEAN"}))

unseen_geos = test_geos - train_geos
fill_map = {}

for gh in unseen_geos:
    row = geo_features[geo_features.index == gh]
    if len(row) == 0:
        continue
    lat = float(row["LATITUDE"].values[0])
    lon = float(row["LONGITUDE"].values[0])
    _, indices = tree.query(np.radians([[lat, lon]]), k=min(5, len(geo_df_known)))
    neighbor_geos = geo_df_known.iloc[indices[0]]["GEOHASH"].values
    for hour in range(24):
        mask = (geo_hour_stats["GEOHASH"].isin(neighbor_geos) & (geo_hour_stats["HOUR"] == hour))
        vals = geo_hour_stats[mask]["NEIGHBOR_MEAN"]
        fill_map[(gh, hour)] = (float(vals.mean()) if len(vals) > 0 else sp_median)

print(f"Fill map: {len(fill_map)} (GEOHASH, HOUR) pairs")

# Apply neighbor fill
sp_tr_nbr = smart_fill(sp_tr_raw, LAG_COLS, sp_geo_hour, sp_hour, sp_median)
sp_vl_nbr = smart_fill(sp_vl_raw, LAG_COLS, sp_geo_hour, sp_hour, sp_median)
sp_te_nbr = smart_fill(sp_te_raw, LAG_COLS, sp_geo_hour, sp_hour, sp_median, fill_map=fill_map)

del sp_tr_raw, sp_vl_raw, sp_te_raw
gc.collect()

model_sp_nbr = make_model()
model_sp_nbr.fit(
    sp_tr_nbr[FEATURES_M3], sp_tr_nbr[TARGET],
    eval_set=(sp_vl_nbr[FEATURES_M3], sp_vl_nbr[TARGET]),
    cat_features=["GEOHASH"],
    use_best_model=True
)

sp_pred_nbr = model_sp_nbr.predict(sp_te_nbr[FEATURES_M3])
sp_metrics_nbr = evaluate(
    "SPATIAL HOLDOUT — Neighbor Fill",
    sp_te_nbr[TARGET].values, sp_pred_nbr,
    sp_te_nbr["SPEED_LIMIT"].values,
    sp_te_nbr["AVERAGE_SPEED"].values
)

improvement = sp_metrics_nbr["r2_ratio"] - sp_metrics_std["r2_ratio"]
print(f"\nR2 improvement (neighbor vs standard): +{improvement:.4f}")

# Save results
results = {
    "val": val_metrics,
    "test": test_metrics,
    "spatial_holdout_std": sp_metrics_std,
    "spatial_holdout_neighbor": sp_metrics_nbr
}

save_json(results, METRICS_M3_PATH)
save_json(
    {"features": FEATURES_M3,
     "cat_features": ["GEOHASH"],
     "target": TARGET},
    FEAT_M3_PATH
)

print("Saved successfully.")
print(f"  Model   -> {MODEL_DIR}/model_03_historical.cbm")
print(f"  Metrics -> {METRICS_M3_PATH}")