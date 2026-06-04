# Traffic-Aware Vehicle Routing for Istanbul

An end-to-end pipeline that integrates machine learning-based traffic speed 
prediction with the Vehicle Routing Problem with Time Windows (VRPTW) for 
logistics planning in Istanbul.

## Overview

This study develops a CatBoost-based traffic speed prediction model trained 
on approximately 19 million rows of 2024 Istanbul traffic data, and integrates 
predictions into a VRPTW solver via Dijkstra shortest-path routing on the 
Istanbul road network.

## Key Results

- M2 model achieves R²=0.856 on temporal test, R²=0.417 on spatial holdout 
  (vs R²=−0.340 for baseline)
- Independent external validation on January 2025 data: R²=0.863–0.884
- Dynamic validation reveals static planning achieves only 19/30 on-time 
  deliveries despite planning for 28/30 (32% error rate)

## Project Structure
├── config.py                     # Path configuration
├── istanbul_constants.py         # Istanbul-specific constants
├── utils.py                      # Shared utility functions
│
├── 01_data_preparation.py        # Raw data processing
├── 02_baseline_model.py          # M1: Baseline CatBoost model
├── 03_geographic_model.py        # M2: Geographic features (operational model)
├── 04_historical_model.py        # M3: Weekly lag features
├── 05_realtime_model.py          # M4: Short-term lag features
├── 06_model_comparison.py        # Model performance comparison
├── 07_validation_2025.py         # External validation on January 2025 data
├── 08_vrp_5points.py             # VRPTW: 5-point scenario
├── 09_vrp_15points.py            # VRPTW: 15-point scenario
├── 10_vrp_30points.py            # VRPTW: 30-point scenario
├── 11_segment_analysis.py        # Esenyurt-Uskudar segment analysis
│
├── data/
│   ├── raw/                      # Raw monthly CSV files (not included)
│   └── README.md                 # Data download instructions
├── models/                       # Trained model files (.cbm, not included)
├── reports/                      # Output figures and metrics (not included)
├── graphs/                       # Istanbul road network (not included)
├── vrp/                          # Edge cache (not included)
└── cache/                        # Weather cache (not included)

## Data

Traffic data is publicly available from the Istanbul Metropolitan Municipality 
Open Data Portal:

https://data.ibb.gov.tr/dataset/hourly-traffic-density-data-set

Place raw CSV files in `data/raw/` before running `01_data_preparation.py`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run scripts in order:

```bash
python 01_data_preparation.py
python 02_baseline_model.py
python 03_geographic_model.py
python 04_historical_model.py
python 05_realtime_model.py
python 06_model_comparison.py
python 07_validation_2025.py
python 08_vrp_5points.py
python 09_vrp_15points.py
python 10_vrp_30points.py
python 11_segment_analysis.py
```

## License

MIT License