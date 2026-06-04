import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from config import MODEL_DIR, REPORT_DIR, METRICS_M1_PATH, METRICS_M2_PATH, METRICS_M3_PATH, METRICS_M4_PATH, METRICS_2025_PATH
from utils import load_json, save_json

# Load all metrics
m01 = load_json(METRICS_M1_PATH)
m02 = load_json(METRICS_M2_PATH)
m03 = load_json(METRICS_M3_PATH)
m04 = load_json(METRICS_M4_PATH)
m25 = load_json(METRICS_2025_PATH)

print("Metrics loaded.")


# Temporal comparison table
temporal = pd.DataFrame([
    {
        "Model":       "M1 - Baseline",
        "R2":          round(m01["test"]["r2_ratio"],  4),
        "RMSE (km/h)": round(m01["test"]["rmse_kmh"], 2),
        "MAE (km/h)":  round(m01["test"]["mae_kmh"],  2),
        "Delta R2":    "--",
    },
    {
        "Model":       "M2 - + Geographic",
        "R2":          round(m02["test"]["r2_ratio"],  4),
        "RMSE (km/h)": round(m02["test"]["rmse_kmh"], 2),
        "MAE (km/h)":  round(m02["test"]["mae_kmh"],  2),
        "Delta R2":    f"+{m02['test']['r2_ratio'] - m01['test']['r2_ratio']:.4f}",
    },
    {
        "Model":       "M3 - + Historical",
        "R2":          round(m03["test"]["r2_ratio"],  4),
        "RMSE (km/h)": round(m03["test"]["rmse_kmh"], 2),
        "MAE (km/h)":  round(m03["test"]["mae_kmh"],  2),
        "Delta R2":    f"+{m03['test']['r2_ratio'] - m02['test']['r2_ratio']:.4f}",
    },
    {
        "Model":       "M4 - + Real-time",
        "R2":          round(m04["test"]["r2_ratio"],  4),
        "RMSE (km/h)": round(m04["test"]["rmse_kmh"], 2),
        "MAE (km/h)":  round(m04["test"]["mae_kmh"],  2),
        "Delta R2":    f"+{m04['test']['r2_ratio'] - m03['test']['r2_ratio']:.4f}",
    },
])

print("TEMPORAL TEST (December 2024)")
print(temporal.to_string(index=False))


# Spatial holdout comparison table
spatial = pd.DataFrame([
    {
        "Model":        "M1 - Baseline",
        "Temporal R2":  round(m01["test"]["r2_ratio"],            4),
        "Spatial R2":   round(m01["spatial_holdout"]["r2_ratio"], 4),
        "Drop":         round(m01["test"]["r2_ratio"] - m01["spatial_holdout"]["r2_ratio"], 4),
    },
    {
        "Model":        "M2 - + Geographic",
        "Temporal R2":  round(m02["test"]["r2_ratio"],            4),
        "Spatial R2":   round(m02["spatial_holdout"]["r2_ratio"], 4),
        "Drop":         round(m02["test"]["r2_ratio"] - m02["spatial_holdout"]["r2_ratio"], 4),
    },
    {
        "Model":        "M3 - Standard Fill",
        "Temporal R2":  round(m03["test"]["r2_ratio"],                4),
        "Spatial R2":   round(m03["spatial_holdout_std"]["r2_ratio"], 4),
        "Drop":         round(m03["test"]["r2_ratio"] - m03["spatial_holdout_std"]["r2_ratio"], 4),
    },
    {
        "Model":        "M3 - Neighbor Fill",
        "Temporal R2":  round(m03["test"]["r2_ratio"],                     4),
        "Spatial R2":   round(m03["spatial_holdout_neighbor"]["r2_ratio"], 4),
        "Drop":         round(m03["test"]["r2_ratio"] - m03["spatial_holdout_neighbor"]["r2_ratio"], 4),
    },
])

print("SPATIAL HOLDOUT COMPARISON")
print(spatial.to_string(index=False))


# Figure 1: Model comparison (R2, RMSE, MAE)
model_names = ["M1\nBaseline", "M2\nGeographic", "M3\nHistorical", "M4\nReal-time"]
r2_vals = [m01["test"]["r2_ratio"], m02["test"]["r2_ratio"], m03["test"]["r2_ratio"], m04["test"]["r2_ratio"]]
rmse_vals = [m01["test"]["rmse_kmh"], m02["test"]["rmse_kmh"], m03["test"]["rmse_kmh"], m04["test"]["rmse_kmh"]]
mae_vals = [m01["test"]["mae_kmh"], m02["test"]["mae_kmh"], m03["test"]["mae_kmh"], m04["test"]["mae_kmh"]]
colors = ["#64748B", "#F59E0B", "#0D9488", "#818CF8"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Model Comparison - Test: December 2024", fontsize=14, fontweight="bold")

# R2 subplot
ax = axes[0]
bars = ax.bar(model_names, r2_vals, color=colors, edgecolor="white", width=0.6)
ax.set_title("R2", fontsize=12, fontweight="bold")
ax.set_ylabel("R2", fontsize=11)
ax.set_ylim(0.80, 0.97)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f"{val:.4f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

# RMSE subplot
ax = axes[1]
bars = ax.bar(model_names, rmse_vals, color=colors, edgecolor="white", width=0.6)
ax.set_title("RMSE (km/h)", fontsize=12, fontweight="bold")
ax.set_ylabel("RMSE", fontsize=11)
ax.set_ylim(5.5, 10.0)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar, val in zip(bars, rmse_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15, f"{val:.2f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

# MAE subplot
ax = axes[2]
bars = ax.bar(model_names, mae_vals, color=colors, edgecolor="white", width=0.6)
ax.set_title("MAE (km/h)", fontsize=12, fontweight="bold")
ax.set_ylabel("MAE", fontsize=11)
ax.set_ylim(3.5, 7.5)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar, val in zip(bars, mae_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f"{val:.2f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "model_comparison.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: model_comparison.png")


# Figure 2: Spatial holdout (M1 vs M2)
fig, ax = plt.subplots(figsize=(8, 5))
fig.suptitle("Temporal Test - Spatial Test", fontsize=13, fontweight="bold")

sp_models = ["M1\nBaseline", "M2\nGeographic"]
temp_r2 = [m01["test"]["r2_ratio"], m02["test"]["r2_ratio"]]
spat_r2 = [m01["spatial_holdout"]["r2_ratio"], m02["spatial_holdout"]["r2_ratio"]]

x, w = np.arange(len(sp_models)), 0.38
b1 = ax.bar(x - w/2, temp_r2, w, label="Temporal Test", color="#0D9488", alpha=0.85)
b2 = ax.bar(x + w/2, spat_r2, w, label="Spatial Test", color="#F59E0B", alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(sp_models, fontsize=11)
ax.set_ylabel("R2", fontsize=12)
ax.set_ylim(-0.45, 1.05)
ax.axhline(y=0, color="black", linewidth=0.8)
ax.legend(fontsize=11)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

for bar in b1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f"{bar.get_height():.3f}",
            ha="center", fontsize=9, color="#0D9488", fontweight="bold")
for bar in b2:
    val = bar.get_height()
    ypos = val + 0.02 if val >= 0 else val - 0.06
    ax.text(bar.get_x() + bar.get_width()/2, ypos, f"{val:.3f}",
            ha="center", fontsize=9, color="#B45309", fontweight="bold")

ax.annotate("", xy=(x[1] + w/2, spat_r2[1] + 0.04), xytext=(x[0] + w/2, spat_r2[0] + 0.04),
            arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.8))
ax.text((x[0] + w/2 + x[1] + w/2) / 2, max(spat_r2) + 0.10, f"+{spat_r2[1]-spat_r2[0]:.3f}",
        color="#EF4444", fontsize=10, fontweight="bold", ha="center")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "spatial_holdout.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: spatial_holdout.png")


# Figure 3: January 2025 validation
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("January 2025 Validation - Year-Gap Generalization Test", fontsize=13, fontweight="bold")

model_lbls = ["M2\nGeographic", "M3\nHistorical"]
r2_2024 = [m02["test"]["r2_ratio"], m03["test"]["r2_ratio"]]
r2_2025 = [m25["M2"]["r2_ratio"], m25["M3"]["r2_ratio"]]
rmse_2024 = [m02["test"]["rmse_kmh"], m03["test"]["rmse_kmh"]]
rmse_2025 = [m25["M2"]["rmse_kmh"], m25["M3"]["rmse_kmh"]]

x, w = np.arange(len(model_lbls)), 0.35

# R2 subplot
ax = axes[0]
b1 = ax.bar(x - w/2, r2_2024, w, label="2024 Test (Dec)", color="#0D9488", alpha=0.85)
b2 = ax.bar(x + w/2, r2_2025, w, label="January 2025", color="#818CF8", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(model_lbls, fontsize=11)
ax.set_title("R2 Comparison", fontsize=12, fontweight="bold")
ax.set_ylabel("R2", fontsize=11)
ax.set_ylim(0.80, 0.97)
ax.legend(fontsize=10)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar, val in zip(b1, r2_2024):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f"{val:.3f}",
            ha="center", fontsize=9, color="#0D9488", fontweight="bold")
for bar, val in zip(b2, r2_2025):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f"{val:.3f}",
            ha="center", fontsize=9, color="#5B21B6", fontweight="bold")

# RMSE subplot
ax = axes[1]
b1 = ax.bar(x - w/2, rmse_2024, w, label="2024 Test (Dec)", color="#0D9488", alpha=0.85)
b2 = ax.bar(x + w/2, rmse_2025, w, label="January 2025", color="#818CF8", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(model_lbls, fontsize=11)
ax.set_title("RMSE (km/h) Comparison", fontsize=12, fontweight="bold")
ax.set_ylabel("RMSE", fontsize=11)
ax.set_ylim(4.0, 8.5)
ax.legend(fontsize=10)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar, val in zip(b1, rmse_2024):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f"{val:.2f}",
            ha="center", fontsize=9, color="#0D9488", fontweight="bold")
for bar, val in zip(b2, rmse_2025):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f"{val:.2f}",
            ha="center", fontsize=9, color="#5B21B6", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "validation_2025.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: validation_2025.png")


# Final summary CSV
final_df = pd.DataFrame([
    {
        "Model":             "M1_baseline",
        "R2_temporal":       m01["test"]["r2_ratio"],
        "RMSE_kmh_temporal": m01["test"]["rmse_kmh"],
        "MAE_kmh_temporal":  m01["test"]["mae_kmh"],
        "R2_spatial":        m01["spatial_holdout"]["r2_ratio"],
        "R2_2025":           None,
    },
    {
        "Model":             "M2_geo",
        "R2_temporal":       m02["test"]["r2_ratio"],
        "RMSE_kmh_temporal": m02["test"]["rmse_kmh"],
        "MAE_kmh_temporal":  m02["test"]["mae_kmh"],
        "R2_spatial":        m02["spatial_holdout"]["r2_ratio"],
        "R2_2025":           m25["M2"]["r2_ratio"],
    },
    {
        "Model":             "M3_historical",
        "R2_temporal":       m03["test"]["r2_ratio"],
        "RMSE_kmh_temporal": m03["test"]["rmse_kmh"],
        "MAE_kmh_temporal":  m03["test"]["mae_kmh"],
        "R2_spatial":        m03["spatial_holdout_neighbor"]["r2_ratio"],
        "R2_2025":           m25["M3"]["r2_ratio"],
    },
    {
        "Model":             "M4_realtime",
        "R2_temporal":       m04["test"]["r2_ratio"],
        "RMSE_kmh_temporal": m04["test"]["rmse_kmh"],
        "MAE_kmh_temporal":  m04["test"]["mae_kmh"],
        "R2_spatial":        None,
        "R2_2025":           None,
    },
])

csv_path = os.path.join(REPORT_DIR, "final_comparison.csv")
final_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print(f"\nSaved: {csv_path}")
print(final_df.to_string(index=False))