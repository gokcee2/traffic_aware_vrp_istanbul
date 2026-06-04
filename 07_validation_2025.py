import os
import gc
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
from datetime import datetime
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from meteostat import Hourly, Point

from config import DATA_2024_PATH, DATA_2025_PATH, MODEL_DIR, REPORT_DIR, CACHE_DIR, METRICS_2025_PATH, FEAT_M2_PATH, FEAT_M3_PATH
from istanbul_constants import TAKSIM, RUSH_HOURS
from utils import build_geo_features, merge_geo_features, build_feature_row, evaluate, load_json, save_json

# Create directories if missing
for d in [REPORT_DIR, CACHE_DIR]:
    os.makedirs(d, exist_ok=True)

TARGET = "SPEED_RATIO"
TARGET_DATE = "2025-01-10"
WEEKDAY = 4

TARGET_POINTS = {
    "Taksim":  "sxk97m",
    "Kadikoy": "sxk9hq",
}


def get_weather(start_dt, end_dt, cache_dir, use_cache=True):
    """Fetch weather data with caching."""
    cache_path = os.path.join(cache_dir, f"weather_{start_dt.date()}_{end_dt.date()}.pkl")
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    taksim_pt = Point(TAKSIM[0], TAKSIM[1])
    data = Hourly(taksim_pt, start_dt, end_dt).fetch()
    weather = data[["temp", "prcp"]].copy().reset_index()
    weather.columns = ["DATETIME", "AVG_TEMP", "PRECIPITATION"]
    weather["AVG_TEMP"] = weather["AVG_TEMP"].ffill().bfill()
    weather["PRECIPITATION"] = weather["PRECIPITATION"].fillna(0)

    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump(weather, f)
    return weather


print("Loading models...")

model_m2 = CatBoostRegressor()
model_m2.load_model(os.path.join(MODEL_DIR, "model_02_geo.cbm"))
model_m3 = CatBoostRegressor()
model_m3.load_model(os.path.join(MODEL_DIR, "model_03_historical.cbm"))
features_m2 = load_json(FEAT_M2_PATH)["features"]
features_m3 = load_json(FEAT_M3_PATH)["features"]

print(f"M2: {len(features_m2)} features")
print(f"M3: {len(features_m3)} features")


print("Loading 2024 metadata...")

df24 = pd.read_parquet(
    DATA_2024_PATH,
    columns=["YEAR", "MONTH", "DAY", "HOUR", "GEOHASH", "ROAD_TYPE", "SPEED_LIMIT", TARGET]
)
df24["DATETIME"] = pd.to_datetime(dict(
    year=df24["YEAR"], month=df24["MONTH"], day=df24["DAY"]
)) + pd.to_timedelta(df24["HOUR"].astype(int), unit="h")

geo_meta = (df24[["GEOHASH", "ROAD_TYPE", "SPEED_LIMIT"]]
            .drop_duplicates("GEOHASH")
            .set_index("GEOHASH"))
geo_hour_mean = (df24.groupby(["GEOHASH", "HOUR"])[TARGET]
                 .mean().rename("GEO_HOUR_MEAN").reset_index())
hour_mean = (df24.groupby("HOUR")[TARGET]
             .mean().rename("HOUR_MEAN").reset_index())
global_median = float(df24[TARGET].median())

lookup_dec = df24[df24["DATETIME"] >= "2024-12-01"][["GEOHASH", "DATETIME", TARGET]].copy()

del df24
gc.collect()
print(f"geo_meta   : {len(geo_meta):,} GEOHASH")
print(f"lookup_dec : {len(lookup_dec):,} rows")


print("Building geographic features...")
geo_features = build_geo_features(geo_meta.index)
print(f"Geographic feature table: {geo_features.shape}")


print("Fetching weather data...")
weather_df = get_weather(datetime(2025, 1, 1), datetime(2025, 1, 31, 23), CACHE_DIR)

weather_cache = {
    row["DATETIME"].hour: (row["AVG_TEMP"], row["PRECIPITATION"])
    for _, row in weather_df.iterrows()
}

print(f"Weather data : {len(weather_df)} rows")
print(f"Temperature  : {weather_df['AVG_TEMP'].min():.1f}-{weather_df['AVG_TEMP'].max():.1f}C")


print("Loading 2025 data...")
df25_raw = pd.read_csv(DATA_2025_PATH)
df25_raw["DATE_TIME"] = pd.to_datetime(df25_raw["DATE_TIME"])
df25_raw["GEOHASH"] = df25_raw["GEOHASH"].astype(str)
df25_raw = df25_raw.sort_values(["GEOHASH", "DATE_TIME"]).reset_index(drop=True)

# Merge with 2024 metadata
df25_raw = df25_raw.merge(geo_meta[["ROAD_TYPE", "SPEED_LIMIT"]].reset_index(), on="GEOHASH", how="left")
df25_raw["SPEED_RATIO_REAL"] = (df25_raw["AVERAGE_SPEED"] / df25_raw["SPEED_LIMIT"])
df25_raw["RATIO_REAL"] = df25_raw["SPEED_RATIO_REAL"]
df25_raw["HOUR"] = df25_raw["DATE_TIME"].dt.hour

# Filter target day for point analysis
df_day = df25_raw[df25_raw["DATE_TIME"].dt.strftime("%Y-%m-%d") == TARGET_DATE].copy()
print(f"df_day (2025-01-10): {len(df_day):,} rows")

# Full January data with time features
df25 = df25_raw.copy()
df25["DATETIME"] = df25["DATE_TIME"]
df25["MONTH"] = df25["DATETIME"].dt.month
df25["WEEKDAY"] = df25["DATETIME"].dt.weekday
df25["IS_WEEKEND"] = (df25["WEEKDAY"] >= 5).astype('int8')
df25["DAY_OF_YEAR"] = df25["DATETIME"].dt.dayofyear
df25["IS_RUSH_HOUR"] = df25["HOUR"].isin(RUSH_HOURS).astype('int8')
df25["IS_HOLIDAY"] = df25["DATETIME"].dt.strftime("%Y-%m-%d").isin(["2025-01-01"]).astype('int8')
df25["HOUR_SIN"] = np.sin(2 * np.pi * df25["HOUR"] / 24)
df25["HOUR_COS"] = np.cos(2 * np.pi * df25["HOUR"] / 24)
df25["MONTH_SIN"] = np.sin(2 * np.pi * df25["MONTH"] / 12)
df25["MONTH_COS"] = np.cos(2 * np.pi * df25["MONTH"] / 12)

# Merge weather data
weather_rename = weather_df.rename(columns={"DATETIME": "DATE_TIME"})
df25 = df25.drop(columns=["AVG_TEMP", "PRECIPITATION"], errors="ignore")
df25 = df25.merge(weather_rename, on="DATE_TIME", how="left")
df25["AVG_TEMP"] = df25["AVG_TEMP"].ffill().bfill()
df25["PRECIPITATION"] = df25["PRECIPITATION"].fillna(0)

# Add geographic features
df25 = merge_geo_features(df25, geo_features)

print(f"df25 (full January): {df25.shape}")
print(f"Unique GEOHASH : {df25['GEOHASH'].nunique()}")
print(f"Missing SPEED_LIMIT: {df25['SPEED_LIMIT'].isna().sum()}")


print("Computing M3 weekly lags...")
LAG_COLS_M3 = ["LAG_168H", "LAG_336H", "MEAN_2W_SAMEHOUR"]

lookup_2025 = (df25[["GEOHASH", "DATETIME", "SPEED_RATIO_REAL"]]
               .rename(columns={"SPEED_RATIO_REAL": TARGET}))
lookup_full = pd.concat([lookup_dec, lookup_2025], ignore_index=True)
del lookup_dec, lookup_2025
gc.collect()

df25_m3 = df25.copy()
dt_168 = df25_m3["DATETIME"] - pd.Timedelta(hours=168)
dt_336 = df25_m3["DATETIME"] - pd.Timedelta(hours=336)

lookup_dict = dict(zip(zip(lookup_full["GEOHASH"], lookup_full["DATETIME"]), lookup_full[TARGET]))
del lookup_full
gc.collect()

df25_m3["LAG_168H"] = [lookup_dict.get((g, t), np.nan) for g, t in zip(df25_m3["GEOHASH"], dt_168)]
df25_m3["LAG_336H"] = [lookup_dict.get((g, t), np.nan) for g, t in zip(df25_m3["GEOHASH"], dt_336)]
df25_m3["MEAN_2W_SAMEHOUR"] = df25_m3[["LAG_168H", "LAG_336H"]].mean(axis=1)
del lookup_dict
gc.collect()

# Fill NaN lags
df25_m3 = df25_m3.merge(geo_hour_mean, on=["GEOHASH", "HOUR"], how="left")
df25_m3 = df25_m3.merge(hour_mean, on=["HOUR"], how="left")
for col in LAG_COLS_M3:
    df25_m3[col] = df25_m3[col].fillna(df25_m3["GEO_HOUR_MEAN"])
    df25_m3[col] = df25_m3[col].fillna(df25_m3["HOUR_MEAN"])
    df25_m3[col] = df25_m3[col].fillna(global_median)
df25_m3.drop(columns=["GEO_HOUR_MEAN", "HOUR_MEAN"], inplace=True)

print(f"NaN after lag fill: {df25_m3[LAG_COLS_M3].isna().sum().to_dict()}")


print("Generating predictions...")
df25["PRED_RATIO_M2"] = model_m2.predict(df25[features_m2])
df25["PRED_SPEED_M2"] = df25["PRED_RATIO_M2"] * df25["SPEED_LIMIT"]

df25["PRED_RATIO_M3"] = model_m3.predict(df25_m3[features_m3])
df25["PRED_SPEED_M3"] = df25["PRED_RATIO_M3"] * df25["SPEED_LIMIT"]

print("Predictions completed.")


print("Computing metrics for full January...")
y_true = df25["SPEED_RATIO_REAL"].values
true_speed = df25["AVERAGE_SPEED"].values

metrics_m2 = evaluate(
    "M2 (Geographic) - Jan 2025",
    y_true, df25["PRED_RATIO_M2"].values,
    df25["SPEED_LIMIT"].values, true_speed
)
metrics_m3 = evaluate(
    "M3 (Historical) - Jan 2025",
    y_true, df25["PRED_RATIO_M3"].values,
    df25["SPEED_LIMIT"].values, true_speed
)


print("Creating scatter plots (hourly comparison)...")
known_ghs = list(geo_meta.index)
colors_hour = {8: "#DC2626", 12: "#F97316", 23: "#2563EB"}
labels_hour = {8: "08:00 - Rush Hour", 12: "12:00 - Noon", 23: "23:00 - Night"}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    "M2 Model - Actual vs Prediction (2025-01-10)\nAll Geohash Cells | Istanbul",
    fontsize=13, fontweight="bold"
)

for ax, hour in zip(axes, [8, 12, 23]):
    dt = pd.Timestamp(f"{TARGET_DATE} {hour:02d}:00:00")
    df_h = df_day[df_day["HOUR"] == hour].dropna(subset=["RATIO_REAL"])
    df_h = df_h[df_h["RATIO_REAL"] > 0]

    rows = []
    for gh in known_ghs:
        if gh not in geo_meta.index:
            continue
        rt = int(geo_meta.loc[gh, "ROAD_TYPE"])
        sl = float(geo_meta.loc[gh, "SPEED_LIMIT"])
        if gh in geo_features.index:
            g = geo_features.loc[gh]
            lat = float(g["LATITUDE"])
            lon = float(g["LONGITUDE"])
            d_c = float(g["DIST_TO_CENTER"])
            d_k = float(g["DIST_TO_KADIKOY"])
            d_b = float(g["DIST_TO_BOSPHORUS"])
            asia = int(g["IS_ASIAN_SIDE"])
            ring = int(g["DIST_RING"])
        else:
            lat, lon = 41.02, 28.97
            d_c, d_k, d_b = 15.0, 15.0, 5.0
            asia, ring = 0, 2
        rows.append({
            "GEOHASH": gh,
            "HOUR": hour,
            "MONTH": dt.month,
            "WEEKDAY": WEEKDAY,
            "IS_WEEKEND": 0,
            "IS_HOLIDAY": 0,
            "DAY_OF_YEAR": dt.dayofyear,
            "IS_RUSH_HOUR": int(hour in RUSH_HOURS),
            "HOUR_SIN": np.sin(2 * np.pi * hour / 24),
            "HOUR_COS": np.cos(2 * np.pi * hour / 24),
            "MONTH_SIN": np.sin(2 * np.pi * dt.month / 12),
            "MONTH_COS": np.cos(2 * np.pi * dt.month / 12),
            "AVG_TEMP": 7.5,
            "PRECIPITATION": 0.0,
            "ROAD_TYPE": rt,
            "SPEED_LIMIT": sl,
            "LATITUDE": lat,
            "LONGITUDE": lon,
            "DIST_TO_CENTER": d_c,
            "DIST_TO_KADIKOY": d_k,
            "DIST_TO_BOSPHORUS": d_b,
            "IS_ASIAN_SIDE": asia,
            "DIST_RING": ring,
        })

    df_feat = pd.DataFrame(rows)
    ratios = np.clip(model_m2.predict(df_feat[features_m2]), 0.05, 2.0)
    pred_df = pd.DataFrame({"GEOHASH": [r["GEOHASH"] for r in rows], "PRED_RATIO": ratios})

    merged = df_h[["GEOHASH", "RATIO_REAL"]].merge(pred_df, on="GEOHASH", how="inner").dropna()
    real_arr = merged["RATIO_REAL"].values
    pred_arr = merged["PRED_RATIO"].values
    mae = float(np.mean(np.abs(pred_arr - real_arr)))
    bias = float(np.mean(pred_arr - real_arr))
    denom = np.sum((real_arr - np.mean(real_arr))**2)
    r2 = float(1 - np.sum((pred_arr - real_arr)**2) / denom if denom > 0 else 0)

    lim_min = min(real_arr.min(), pred_arr.min()) - 0.05
    lim_max = max(real_arr.max(), pred_arr.max()) + 0.05

    ax.scatter(real_arr, pred_arr, color=colors_hour[hour], alpha=0.4, s=15, edgecolors="none", zorder=3)
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.5, alpha=0.6, label="Perfect prediction")
    z = np.polyfit(real_arr, pred_arr, 1)
    x_l = np.linspace(lim_min, lim_max, 100)
    ax.plot(x_l, np.poly1d(z)(x_l), color=colors_hour[hour], linewidth=2, alpha=0.8, label="Trend")

    ax.set_xlabel("Actual Ratio (2025)", fontsize=10)
    ax.set_ylabel("M2 Predicted Ratio", fontsize=10)
    ax.set_title(labels_hour[hour], fontsize=11, fontweight="bold")
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.95,
            f"n = {len(merged):,}\nMAE = {mae:.3f}\nBias = {bias:+.3f}\nR2 = {r2:.3f}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85))
    ax.legend(fontsize=8, loc="lower right")
    print(f"Hour {hour:02d}: n={len(merged):,} | MAE={mae:.3f} | R2={r2:.3f}")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "scatter_m2_actual_2025.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: scatter_m2_actual_2025.png")


print("Creating 24-hour point validation plots...")
hours = list(range(24))
hour_labels = [f"{h:02d}:00" for h in hours]

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle(
    f"M2 Model - Point-Based 24-Hour Validation\n{TARGET_DATE} | Actual Data - M2 Prediction",
    fontsize=13, fontweight="bold"
)

for col_idx, (point_name, target_gh) in enumerate(TARGET_POINTS.items()):
    pred_list, real_list, mae_list = [], [], []

    for hour in hours:
        avg_temp, prcp = weather_cache.get(hour, (7.5, 0.0))

        df_h = df_day[(df_day["HOUR"] == hour) & (df_day["GEOHASH"] == target_gh)]
        real_ratio = (float(df_h["RATIO_REAL"].mean()) if len(df_h) > 0 else np.nan)
        real_list.append(real_ratio)

        row = pd.DataFrame([build_feature_row(target_gh, hour, TARGET_DATE, WEEKDAY, 0, avg_temp, prcp, geo_meta, geo_features)])
        pred_ratio = float(np.clip(model_m2.predict(row[features_m2]), 0.05, 2.0)[0])
        pred_list.append(pred_ratio)

        mae_list.append(abs(pred_ratio - real_ratio) if not np.isnan(real_ratio) else np.nan)

    avg_mae = np.nanmean(mae_list)
    print(f"{point_name} ({target_gh}): avg MAE={avg_mae:.3f}")

    ax1 = axes[0, col_idx]
    ax1.plot(hours, real_list, "o-", color="#374151", linewidth=2.5, markersize=6, label="Actual Data", zorder=5)
    ax1.plot(hours, pred_list, "s--", color="#2563EB", linewidth=2, markersize=5, label="M2 Prediction", alpha=0.9, zorder=4)
    ax1.axvspan(6.5, 9.5, alpha=0.08, color="#DC2626")
    ax1.axvspan(15.5, 18.5, alpha=0.08, color="#DC2626")
    ax1.set_xticks(hours[::2])
    ax1.set_xticklabels([hour_labels[h] for h in hours[::2]], rotation=45, fontsize=8)
    ax1.set_ylabel("Speed Ratio", fontsize=10)
    ax1.set_title(f"{point_name} ({target_gh})", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.set_ylim(0.3, 1.2)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.spines[["top", "right"]].set_visible(False)

    ax2 = axes[1, col_idx]
    bar_colors = ["#DC2626" if h in RUSH_HOURS else "#2563EB" for h in hours]
    ax2.bar(hours, [m if not np.isnan(m) else 0 for m in mae_list],
            color=bar_colors, alpha=0.8, edgecolor="white", width=0.7)
    ax2.axhline(avg_mae, color="#374151", linestyle="--", linewidth=1.5, label=f"Avg MAE = {avg_mae:.3f}")
    ax2.set_xticks(hours[::2])
    ax2.set_xticklabels([hour_labels[h] for h in hours[::2]], rotation=45, fontsize=8)
    ax2.set_ylabel("MAE", fontsize=10)
    ax2.set_title(f"{point_name} - Hourly MAE", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "point_based_24h.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: point_based_24h.png")


print("Saving results...")
save_json({
    "M2": {**metrics_m2, "n_samples": int(len(df25)), "weather_source": "meteostat_taksim"},
    "M3": {**metrics_m3, "n_samples": int(len(df25)), "weather_source": "meteostat_taksim"}
}, METRICS_2025_PATH)

print(f"Saved: {METRICS_2025_PATH}")
print(f"M2: R2={metrics_m2['r2_ratio']:.4f} | RMSE={metrics_m2['rmse_kmh']:.2f} km/h")
print(f"M3: R2={metrics_m3['r2_ratio']:.4f} | RMSE={metrics_m3['rmse_kmh']:.2f} km/h")