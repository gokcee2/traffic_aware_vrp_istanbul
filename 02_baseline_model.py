import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import DATA_2024_PATH, MODEL_DIR, REPORT_DIR, METRICS_M1_PATH, FEAT_M1_PATH
from istanbul_constants import RUSH_HOURS, SPLIT_VAL_START, SPLIT_TEST_START
from utils import evaluate, make_model, load_json, save_json

# Create directories if missing
for d in [MODEL_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# Target variable and M1 features
TARGET = "SPEED_RATIO"
FEATURES_M1 = [
    "GEOHASH",
    "ROAD_TYPE", "SPEED_LIMIT",
    "HOUR_SIN", "HOUR_COS", "MONTH_SIN", "MONTH_COS",
    "WEEKDAY", "IS_WEEKEND", "IS_HOLIDAY",
    "DAY_OF_YEAR", "IS_RUSH_HOUR",
    "AVG_TEMP", "PRECIPITATION",
]

# Load data
df = pd.read_parquet(DATA_2024_PATH)

# Add rush hour indicator
df["IS_RUSH_HOUR"] = df["HOUR"].isin(RUSH_HOURS).astype('int8')

print(f"Shape          : {df.shape}")
print(f"Date range     : {df['DATETIME'].min()} -> {df['DATETIME'].max()}")
print(f"Unique GEOHASH : {df['GEOHASH'].nunique()}")

# Temporal split
train = df[df["DATETIME"] < SPLIT_VAL_START].copy()
val = df[(df["DATETIME"] >= SPLIT_VAL_START) & (df["DATETIME"] < SPLIT_TEST_START)].copy()
test = df[df["DATETIME"] >= SPLIT_TEST_START].copy()

print(f"Train : {len(train):,} ({len(train)/len(df):.1%})")
print(f"Val   : {len(val):,} ({len(val)/len(df):.1%})")
print(f"Test  : {len(test):,} ({len(test)/len(df):.1%})")

# Train M1 model
model_m1 = make_model()
model_m1.fit(
    train[FEATURES_M1], train[TARGET],
    eval_set=(val[FEATURES_M1], val[TARGET]),
    cat_features=["GEOHASH"],
    use_best_model=True
)

# Save model
model_m1.save_model(os.path.join(MODEL_DIR, "model_01_baseline.cbm"))

# Predictions
val_pred = model_m1.predict(val[FEATURES_M1])
test_pred = model_m1.predict(test[FEATURES_M1])

# Evaluate on validation and test sets
val_metrics = evaluate(
    "VAL  (Oct-Nov)",
    val[TARGET].values, val_pred,
    val["SPEED_LIMIT"].values,
    val["AVERAGE_SPEED"].values
)

test_metrics = evaluate(
    "TEST (Dec)",
    test[TARGET].values, test_pred,
    test["SPEED_LIMIT"].values,
    test["AVERAGE_SPEED"].values
)

# Spatial holdout test
geo_list = df[["GEOHASH"]].drop_duplicates().reset_index(drop=True)
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(geo_list, groups=geo_list["GEOHASH"]))

train_geos = set(geo_list.iloc[train_idx]["GEOHASH"])
test_geos = set(geo_list.iloc[test_idx]["GEOHASH"])

print(f"Train GEOHASH : {len(train_geos)}")
print(f"Test GEOHASH  : {len(test_geos)}")
print(f"Overlap       : {len(train_geos & test_geos)} (should be 0)")

sp_all_train = df[df["GEOHASH"].isin(train_geos)].copy()
sp_test = df[df["GEOHASH"].isin(test_geos)].copy()

sp_train = sp_all_train[sp_all_train["DATETIME"] < SPLIT_VAL_START].copy()
sp_val = sp_all_train[(sp_all_train["DATETIME"] >= SPLIT_VAL_START) & (sp_all_train["DATETIME"] < SPLIT_TEST_START)].copy()

print(f"\nSpatial train : {len(sp_train):,}")
print(f"Spatial val   : {len(sp_val):,}")
print(f"Spatial test  : {len(sp_test):,}")

# Train on spatial split
model_m1_sp = make_model()
model_m1_sp.fit(
    sp_train[FEATURES_M1], sp_train[TARGET],
    eval_set=(sp_val[FEATURES_M1], sp_val[TARGET]),
    cat_features=["GEOHASH"],
    use_best_model=True
)

# Evaluate on unseen geohashes
sp_pred = model_m1_sp.predict(sp_test[FEATURES_M1])
sp_metrics = evaluate(
    "SPATIAL HOLDOUT (unseen GEOHASH)",
    sp_test[TARGET].values, sp_pred,
    sp_test["SPEED_LIMIT"].values,
    sp_test["AVERAGE_SPEED"].values
)

# Save results
results = {
    "val": val_metrics,
    "test": test_metrics,
    "spatial_holdout": sp_metrics
}

save_json(results, METRICS_M1_PATH)
save_json(
    {"features": FEATURES_M1,
     "cat_features": ["GEOHASH"],
     "target": TARGET},
    FEAT_M1_PATH
)

print("Saved successfully.")
print(f"  Model   -> {MODEL_DIR}/model_01_baseline.cbm")
print(f"  Metrics -> {METRICS_M1_PATH}")