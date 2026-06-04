import os
import re
import numpy as np
import pandas as pd
import geohash2
import osmnx as ox
from tqdm import tqdm
from datetime import datetime
from meteostat import Stations, Hourly
import warnings
warnings.filterwarnings("ignore")

from config import GRAPH_PATH, DATA_DIR, DATA_2024_PATH
from istanbul_constants import (
    ROAD_TYPE_MAP, SPEED_RANGE, DEFAULT_SPEED,
    PROXY_RANGE, SPLIT_VAL_START, SPLIT_TEST_START,
    NIGHT_HOURS
)

try:
    import holidays as holidays_lib
    HOLIDAYS_LIB = True
except ImportError:
    HOLIDAYS_LIB = False
    print("holidays library not found: pip install holidays")

RAW_DIR = os.path.join(DATA_DIR, "raw")

DTYPES = {
    'LATITUDE': 'float32',
    'LONGITUDE': 'float32',
    'AVERAGE_SPEED': 'float32',
    'MINIMUM_SPEED': 'float32',
    'MAXIMUM_SPEED': 'float32',
    'NUMBER_OF_VEHICLES': 'int32'
}

# Check files
missing = []
for month in range(1, 13):
    path = os.path.join(RAW_DIR, f"traffic_density_2024{month:02d}.csv")
    if not os.path.exists(path):
        missing.append(month)

if missing:
    print(f"Missing files: {missing}")
else:
    print("All 12 month files are available.")

# Read and concatenate CSVs
processed_months = []
for month in range(1, 13):
    path = os.path.join(RAW_DIR, f"traffic_density_2024{month:02d}.csv")
    df_m = pd.read_csv(path, dtype=DTYPES, parse_dates=['DATE_TIME'])
    df_m.drop(columns=["MINIMUM_SPEED", "MAXIMUM_SPEED", "NUMBER_OF_VEHICLES", "GEOHASH"], inplace=True, errors='ignore')
    processed_months.append(df_m)
    print(f"Month {month:02d}: {len(df_m):,} rows")
    del df_m

df = pd.concat(processed_months, ignore_index=True)
del processed_months
print(f"\nCombined data: {df.shape[0]:,} rows")

# Basic check
print(f"Shape: {df.shape}")
print(df.isna().sum()[df.isna().sum() > 0])

# Date features
df["DATETIME"] = pd.to_datetime(dict(
    year=df["DATE_TIME"].dt.year,
    month=df["DATE_TIME"].dt.month,
    day=df["DATE_TIME"].dt.day,
    hour=df["DATE_TIME"].dt.hour
))

df["YEAR"] = df["DATE_TIME"].dt.year.astype('int16')
df["MONTH"] = df["DATE_TIME"].dt.month.astype('int16')
df["DAY"] = df["DATE_TIME"].dt.day.astype('int16')
df["HOUR"] = df["DATE_TIME"].dt.hour.astype('int16')
df["WEEKDAY"] = df["DATE_TIME"].dt.weekday.astype('int16')
df["DAY_OF_YEAR"] = df["DATE_TIME"].dt.dayofyear.astype('int16')
df["IS_WEEKEND"] = (df["DATE_TIME"].dt.weekday >= 5).astype('int8')

df["HOUR_SIN"] = np.sin(2 * np.pi * df["HOUR"] / 24).astype('float32')
df["HOUR_COS"] = np.cos(2 * np.pi * df["HOUR"] / 24).astype('float32')
df["MONTH_SIN"] = np.sin(2 * np.pi * df["MONTH"] / 12).astype('float32')
df["MONTH_COS"] = np.cos(2 * np.pi * df["MONTH"] / 12).astype('float32')

df.drop(columns=["DATE_TIME"], inplace=True)
print("Date features added.")

# Holidays
if HOLIDAYS_LIB:
    tr_holidays = holidays_lib.Turkey(years=2024)
    holiday_dates = set(tr_holidays.keys())
else:
    holiday_dates = set()

extra = [
    datetime(2024, 4, 9).date(), datetime(2024, 4, 10).date(),
    datetime(2024, 4, 11).date(), datetime(2024, 4, 12).date(),
    datetime(2024, 6, 14).date(), datetime(2024, 6, 15).date(),
    datetime(2024, 6, 16).date(), datetime(2024, 6, 17).date(),
    datetime(2024, 6, 18).date(), datetime(2024, 6, 19).date(),
]
holiday_dates = holiday_dates.union(set(extra))

df["IS_HOLIDAY"] = df["DATETIME"].dt.date.isin(holiday_dates).astype('int8')
print(f"Number of holiday rows: {df['IS_HOLIDAY'].sum():,}")

# Add geohash (precision=6)
coords = df[["LATITUDE", "LONGITUDE"]].drop_duplicates().copy()
coords["GEOHASH"] = [geohash2.encode(float(lat), float(lon), precision=6) for lat, lon in zip(coords["LATITUDE"], coords["LONGITUDE"])]
df = df.merge(coords, on=["LATITUDE", "LONGITUDE"], how="left")

print(f"Unique GEOHASH: {df['GEOHASH'].nunique()}")
print(f"GEOHASH NaN: {df['GEOHASH'].isna().sum()}")

# OSM road type and speed limit functions
def road_type_code(hw):
    if hw is None:
        return 6
    if isinstance(hw, list):
        hw = hw[0] if hw else "residential"
    hw = str(hw).lower()
    for key, code in ROAD_TYPE_MAP.items():
        if key in hw:
            return code
    return 6

def parse_speed(raw):
    if raw is None:
        return None
    if isinstance(raw, list):
        raw = raw[0]
    if isinstance(raw, str):
        nums = re.findall(r"\d+", raw)
        return float(nums[0]) if nums else None
    try:
        return float(raw)
    except:
        return None

print("Loading OSM graph...")
G = ox.load_graphml(GRAPH_PATH)
print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

coords_unique = df[["LATITUDE", "LONGITUDE"]].drop_duplicates().reset_index(drop=True)
road_types, osm_speeds, osm_valid = [], [], []
error_count = 0

for lat, lon in tqdm(coords_unique.values, desc="OSM query"):
    try:
        u, v, k = ox.distance.nearest_edges(G, X=float(lon), Y=float(lat))
        data = G[u][v][k]
        rt = road_type_code(data.get("highway"))
        sp = parse_speed(data.get("maxspeed"))
        lo, hi = SPEED_RANGE.get(rt, (10, 60))
        valid = (sp is not None) and (lo <= sp <= hi)
    except Exception:
        rt, sp, valid = 6, None, False
        error_count += 1

    road_types.append(rt)
    osm_speeds.append(sp if valid else None)
    osm_valid.append(valid)

print(f"Failed queries: {error_count} / {len(coords_unique)}")
print(f"Valid OSM speed ratio: {sum(osm_valid) / len(osm_valid):.1%}")

coords_unique["ROAD_TYPE"] = road_types
coords_unique["SPEED_LIMIT_OSM"] = osm_speeds
coords_unique["OSM_VALID"] = osm_valid

df = df.merge(coords_unique[["LATITUDE", "LONGITUDE", "ROAD_TYPE", "SPEED_LIMIT_OSM", "OSM_VALID"]], on=["LATITUDE", "LONGITUDE"], how="left")

# Free-flow proxy speed limit
night_mask = df["HOUR"].isin(NIGHT_HOURS)
free_flow = df[night_mask].groupby("GEOHASH")["AVERAGE_SPEED"].quantile(0.85).rename("SPEED_LIMIT_PROXY").reset_index()
df = df.merge(free_flow, on="GEOHASH", how="left")

lo_map = df["ROAD_TYPE"].map({k: v[0] for k, v in PROXY_RANGE.items()}).fillna(10)
hi_map = df["ROAD_TYPE"].map({k: v[1] for k, v in PROXY_RANGE.items()}).fillna(65)

df["SPEED_LIMIT_PROXY"] = np.where(
    df["SPEED_LIMIT_PROXY"].notna(),
    df["SPEED_LIMIT_PROXY"].clip(lower=lo_map, upper=hi_map),
    np.nan
)
print(f"Proxy coverage: {df['SPEED_LIMIT_PROXY'].notna().mean():.1%}")

# Hybrid speed limit
osm_mask = df["OSM_VALID"] & df["SPEED_LIMIT_OSM"].notna()
proxy_mask = df["SPEED_LIMIT_PROXY"].notna()

df["SPEED_LIMIT"] = np.where(
    osm_mask,
    df["SPEED_LIMIT_OSM"],
    np.where(proxy_mask, df["SPEED_LIMIT_PROXY"], df["ROAD_TYPE"].map(DEFAULT_SPEED).fillna(50))
).astype(float)

df["SPEED_LIMIT_SOURCE"] = np.where(osm_mask, "osm", np.where(proxy_mask, "proxy", "default"))
df["SPEED_LIMIT"] = df["SPEED_LIMIT"].clip(upper=120)
df.drop(columns=["SPEED_LIMIT_OSM", "SPEED_LIMIT_PROXY", "OSM_VALID"], inplace=True)

print("Speed limit source distribution:")
print(df["SPEED_LIMIT_SOURCE"].value_counts(normalize=True).round(3))

# Speed ratio
df["SPEED_LIMIT"] = df["SPEED_LIMIT"].clip(lower=1)
df["RAW_RATIO"] = df["AVERAGE_SPEED"] / df["SPEED_LIMIT"]
df["SPEED_RATIO"] = df["RAW_RATIO"].clip(0, 2.0)
print(f"Congested traffic ratio (SPEED_RATIO < 1.0): {(df['SPEED_RATIO'] < 1.0).mean():.1%}")

# Weather data
print("Fetching weather data...")
start = datetime(2024, 1, 1)
end = datetime(2024, 12, 31, 23)

stations = Stations().nearby(41.0082, 28.9784).fetch(3)
weather_list = []
for sid in stations.index:
    w = Hourly(sid, start, end).fetch()
    if len(w) > 0:
        weather_list.append(w)

weather = (pd.concat(weather_list)
           .reset_index()
           .groupby("time")
           .mean(numeric_only=True)
           .reset_index()
           .rename(columns={"time": "DATETIME", "temp": "AVG_TEMP", "prcp": "PRECIPITATION"})
           [["DATETIME", "AVG_TEMP", "PRECIPITATION"]])

df = df.drop(columns=["AVG_TEMP", "PRECIPITATION"], errors="ignore")
df = df.merge(weather, on="DATETIME", how="left")
print(f"AVG_TEMP NaN: {df['AVG_TEMP'].isna().mean():.2%}")

# Fill missing weather values
df = df.sort_values("DATETIME").reset_index(drop=True)
split1 = pd.Timestamp(SPLIT_VAL_START)
split2 = pd.Timestamp(SPLIT_TEST_START)

train_mask = df["DATETIME"] < split1
val_mask = (df["DATETIME"] >= split1) & (df["DATETIME"] < split2)
test_mask = df["DATETIME"] >= split2

for mask in [train_mask, val_mask, test_mask]:
    sub = df.loc[mask, ["AVG_TEMP", "PRECIPITATION"]].copy()
    sub["AVG_TEMP"] = sub["AVG_TEMP"].ffill().bfill()
    sub["PRECIPITATION"] = sub["PRECIPITATION"].fillna(0)
    df.loc[mask, "AVG_TEMP"] = sub["AVG_TEMP"]
    df.loc[mask, "PRECIPITATION"] = sub["PRECIPITATION"]

print(f"AVG_TEMP after fill: {df['AVG_TEMP'].isna().sum()}")
print(f"PRECIPITATION after fill: {df['PRECIPITATION'].isna().sum()}")

# NaN check
nan_check = df.isna().sum()
if nan_check.sum() > 0:
    print("Columns with NaN values:")
    print(nan_check[nan_check > 0])
else:
    print("No NaN values.")
print(f"Shape: {df.shape}")

# Save to parquet
SAVE_COLS = [
    "LATITUDE", "LONGITUDE", "GEOHASH", "DATETIME",
    "AVERAGE_SPEED", "SPEED_LIMIT", "SPEED_LIMIT_SOURCE",
    "ROAD_TYPE", "SPEED_RATIO", "RAW_RATIO",
    "YEAR", "MONTH", "DAY", "HOUR", "DAY_OF_YEAR",
    "WEEKDAY", "IS_WEEKEND", "IS_HOLIDAY",
    "AVG_TEMP", "PRECIPITATION",
    "HOUR_SIN", "HOUR_COS", "MONTH_SIN", "MONTH_COS"
]

missing_cols = [c for c in SAVE_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing columns: {missing_cols}")

df_save = df[SAVE_COLS].sort_values(["GEOHASH", "DATETIME"]).reset_index(drop=True)
df_save.to_parquet(DATA_2024_PATH, index=False)
print(f"Saved: {DATA_2024_PATH}")
print(f"Shape: {df_save.shape}")

# Final check
df_check = pd.read_parquet(DATA_2024_PATH)
print(f"Row count: {len(df_check):,}")
print(f"Unique GEOHASH: {df_check['GEOHASH'].nunique()}")
print(f"Date range: {df_check['DATETIME'].min()} -> {df_check['DATETIME'].max()}")