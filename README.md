# Terminal Volume Forecasting

Forecast daily package volume at logistics terminals (locations), using historical volume data and calendar/holiday structure.

## Problem

Operations need forward-looking daily volume by location to plan capacity and staffing. This project:

1. Explores patterns in historical daily volume across locations (weekday/weekend rhythms, holidays, anomalies, data quality).
2. Builds and compares time-series models that forecast each location’s daily volume.
3. Evaluates models with expanding-origin (walk-forward) validation, then produces forecasts for a held-out test window and a true future horizon.

## Data (required locally)

The source data is **not included in this repository** (removed to maintain privacy).

To run the notebooks you need a local CSV named:

```text
data.csv
```

placed at the project root (same folder as this `README.md`). The loader expects columns, in order:

| Column     | Description                                      |
|------------|--------------------------------------------------|
| `date`     | Daily date (`YYYY-MM-DD`)                        |
| `location` | Location / terminal identifier                   |
| `actual`   | Observed daily package volume                    |

See `src/config.py` for the configured path and schema. Without `data.csv`, the notebooks will fail at the load step.

## Public entry points

Start here:

| Notebook | Purpose |
|----------|---------|
| [`notebooks/EDA.ipynb`](notebooks/EDA.ipynb) | Exploratory analysis: missingness, day-of-week patterns, location scale, holidays, anomalies (e.g. Locations 2 and 5), and autocorrelation structure. |
| [`notebooks/modeling.ipynb`](notebooks/modeling.ipynb) | End-to-end forecasting: prepare data, run the shared pipeline, compare seasonal-naive / ETS / SARIMA / SARIMAX, inspect fold metrics, and produce test + future forecasts (with optional prediction intervals). |

Reusable logic lives under `src/`; the notebooks are the runbooks that wire it together.

## Repository layout

```text
terminal_forecasting/
├── data.csv                 # Local only (not in git) — required to run
├── requirements.txt
├── notebooks/
│   ├── EDA.ipynb            # Entry point: exploration
│   └── modeling.ipynb       # Entry point: modeling & evaluation
├── assets/
│   └── fonts/               # Fonts used by the shared chart style
└── src/
    ├── config.py            # Paths, column names, forecast windows, viz defaults
    ├── data_loader.py       # Load and validate data.csv
    ├── preprocessing.py     # Complete the location–date calendar; flag missing days
    ├── date_features.py     # Calendar / holiday features (nationwide, federal, provincial)
    ├── modeling/            # Pipeline, splits, imputation, models, metrics
    ├── visualization/       # Plotting helpers (EDA + model diagnostics)
    └── reporting/           # Tabular summaries (volume, holidays, fold WAPE, etc.)
```

### What each area does

- **`notebooks/`** — Human-facing workflow. Open these first.
- **`src/config.py`** — Single place for data path, column names, test/future windows, and visualization style settings.
- **`src/data_loader.py` / `preprocessing.py` / `date_features.py`** — Ingest the CSV, fill missing location–date rows (flagged, not assumed zero), and attach calendar/holiday features.
- **`src/modeling/`** — Forecast pipeline: same-weekday-last-week imputation, expanding-origin splits, pluggable models (seasonal naive, ETS, SARIMA, SARIMAX), and WAPE/MAE scoring on observed days only.
- **`src/visualization/`** — Shared chart styling and plots used by both notebooks (missingness, day-of-week heatmaps, forecasts, fold WAPE, etc.).
- **`src/reporting/`** — Small helpers that return summary tables rather than figures.
- **`assets/`** — Static assets (fonts) for consistent chart appearance.

## Quick start

```bash
# From the project root (terminal_forecasting/)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Place your private data.csv in this folder, then:
jupyter notebook notebooks/EDA.ipynb
# or
jupyter notebook notebooks/modeling.ipynb
```

Typical order: run **EDA** to understand the data, then **modeling** to train, compare, and forecast.

## Modeling snapshot

In `modeling.ipynb`, models are compared with expanding-origin validation (often monthly folds), then scored on a held-out test window (**2026-03-08 – 2026-04-04**) and used to forecast a future horizon with no actuals (**2026-04-05 – 2026-05-30**). Primary metric is **WAPE** (with MAE alongside). When enabled, supported models also return **90% prediction intervals**.

## License / privacy

Code and documentation in this repo are intended for sharing. Underlying volume data is private and must be supplied by the user locally as `data.csv`.
