import os
import numpy as np
import pandas as pd

from config import DATA_2024_PATH, MODEL_DIR, REPORT_DIR, METRICS_M4_PATH, FEAT_M4_PATH
from istanbul_constants import RUSH_HOURS, SPLIT_VAL_START, SPLIT_TEST_START
from utils import evaluate, make_model, build_geo_features, merge_geo_features, save_json

# Create directories if missing
for d in [MODEL_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# Target variable and M4 features (includes short-term lags)
TARGET = "SPEED_RATIO"
LAG_COLS = ["LAG_1H", "LAG_2H", "LAG_3H", "ROLL_3H"]

FEATURES_M4 = [
    "GEOHASH",
    "ROAD_TYPE", "SPEED_LIMIT",
    "HOUR_SIN", "HOUR_COS", "MONTH_SIN", "MONTH_COS",
    "WEEKDAY", "IS_WEEKEND", "IS_HOLIDAY",
    "DAY_OF_YEAR", "IS_RUSH_HOUR",
    "AVG_TEMP", "PRECIPITATION",
    "LAG_1H", "LAG_2H", "LAG_3H", "ROLL_3H",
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
print("Geographic features added.")

# Short-term lag calculation
df["LAG_1H"] = df.groupby("GEOHASH")[TARGET].shift(1)
df["LAG_2H"] = df.groupby("GEOHASH")[TARGET].shift(2)
df["LAG_3H"] = df.groupby("GEOHASH")[TARGET].shift(3)
df["ROLL_3H"] = df.groupby("GEOHASH")[TARGET].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).mean()
)

print("Lag NaN ratios (before split):")
print(df[LAG_COLS].isna().mean().round(4))

# Temporal split
train = df[df["DATETIME"] < SPLIT_VAL_START].copy()
val = df[(df["DATETIME"] >= SPLIT_VAL_START) & (df["DATETIME"] < SPLIT_TEST_START)].copy()
test = df[df["DATETIME"] >= SPLIT_TEST_START].copy()

print(f"Train : {len(train):,} ({len(train)/len(df):.1%})")
print(f"Val   : {len(val):,} ({len(val)/len(df):.1%})")
print(f"Test  : {len(test):,} ({len(test)/len(df):.1%})")


def smart_fill(df_in, lag_cols, geo_hour_mean, hour_mean, global_median):
    """Fills NaN lag values with hierarchical means."""
    out = df_in.copy()
    out = out.merge(geo_hour_mean, on=["GEOHASH", "HOUR"], how="left")
    out = out.merge(hour_mean, on=["HOUR"], how="left")
    for col in lag_cols:
        out[col] = out[col].fillna(out["GEO_HOUR_MEAN"])
        out[col] = out[col].fillna(out["HOUR_MEAN"])
        out[col] = out[col].fillna(global_median)
    out.drop(columns=["GEO_HOUR_MEAN", "HOUR_MEAN"], inplace=True)
    return out


# Calculate fill statistics from training data
geo_hour_mean = (train.groupby(["GEOHASH", "HOUR"])[TARGET]
                 .mean().rename("GEO_HOUR_MEAN").reset_index())
hour_mean = (train.groupby("HOUR")[TARGET]
             .mean().rename("HOUR_MEAN").reset_index())
global_median = float(train[TARGET].median())

# Apply fill
train_rt = smart_fill(train, LAG_COLS, geo_hour_mean, hour_mean, global_median)
val_rt = smart_fill(val, LAG_COLS, geo_hour_mean, hour_mean, global_median)
test_rt = smart_fill(test, LAG_COLS, geo_hour_mean, hour_mean, global_median)

print("NaN after fill (should be all zeros):")
for name, d in [("Train", train_rt), ("Val", val_rt), ("Test", test_rt)]:
    print(f"  {name}: {d[LAG_COLS].isna().sum().to_dict()}")

# Train M4 model
model_m4 = make_model()
model_m4.fit(
    train_rt[FEATURES_M4], train_rt[TARGET],
    eval_set=(val_rt[FEATURES_M4], val_rt[TARGET]),
    cat_features=["GEOHASH"],
    use_best_model=True
)

model_m4.save_model(os.path.join(MODEL_DIR, "model_04_realtime.cbm"))
print("Model saved.")

# Predictions on validation and test sets
val_pred = model_m4.predict(val_rt[FEATURES_M4])
test_pred = model_m4.predict(test_rt[FEATURES_M4])

# Evaluate on validation set
val_metrics = evaluate(
    "VAL  (Oct-Nov)",
    val_rt[TARGET].values, val_pred,
    val_rt["SPEED_LIMIT"].values,
    val_rt["AVERAGE_SPEED"].values
)

# Evaluate on test set
test_metrics = evaluate(
    "TEST (Dec)",
    test_rt[TARGET].values, test_pred,
    test_rt["SPEED_LIMIT"].values,
    test_rt["AVERAGE_SPEED"].values
)

# Save results
save_json(
    {"val": val_metrics, "test": test_metrics},
    METRICS_M4_PATH
)
save_json(
    {"features": FEATURES_M4,
     "cat_features": ["GEOHASH"],
     "target": TARGET},
    FEAT_M4_PATH
)

print("Saved successfully.")
print(f"  Model   -> {MODEL_DIR}/model_04_realtime.cbm")
print(f"  Metrics -> {METRICS_M4_PATH}")