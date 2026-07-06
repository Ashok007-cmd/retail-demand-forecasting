# Retail Demand Forecasting — Corporación Favorita

Forecast daily unit sales across thousands of store × product combinations over a 16-day
horizon, using a hybrid Prophet + gradient boosting pipeline with MLflow experiment tracking.

[![CI](https://github.com/Ashok007-cmd/retail-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashok007-cmd/retail-demand-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

Given the [Corporación Favorita Grocery Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
dataset (~4.8M rows of store-level sales, promotions, holidays, and oil prices), this project
turns raw transactional time series into a supervised learning problem and trains gradient
boosting models to forecast unit sales 16 days ahead.

**Pipeline:** download → ingest/merge → preprocess → feature engineering → train
(global + per-family models) → evaluate → track in MLflow.

## Why gradient boosting, not ARIMA / LSTM?

- ARIMA is computationally prohibitive at this scale (thousands of independent series)
- Gradient boosting outperforms LSTM on structured tabular time-series data in practice
- LightGBM/XGBoost naturally learn cross-series interactions (a single model sees every
  store/item, instead of one model per series)

## Feature engineering

| Category | Description | Example |
|----------|-------------|---------|
| **Lag features** | Prior values at fixed intervals (up to 2 years back) | `sales.shift(7)`, `sales.shift(364)` |
| **Rolling statistics** | Moving mean/std/min/max, shifted to avoid leaking the current day | `rolling(14).mean()` on `shift(1)` |
| **Date/time** | Calendar decomposition + cyclical (sin/cos) encoding | `dayofweek`, `is_month_end`, payday flags |
| **Exogenous** | Oil price (rolling stats), holiday proximity, earthquake recovery window | `days_to_next_holiday` |
| **Prophet** | Per-family trend/seasonality decomposition fed in as features | `prophet_yhat`, `prophet_trend` |

## Evaluation

**RMSLE** (Root Mean Squared Logarithmic Error), weighted 1.25× for perishables:

- Penalizes proportional error, not absolute error (15 vs 10 costs the same as 1500 vs 1000)
- Log transform means under-prediction (stockouts) and over-prediction (waste) are penalized
  asymmetrically in a way that matches retail economics

The train/validation split is **date-based**, not row-based — the last `holdout_days` calendar
days are held out for every store/item series, and a separate, smaller `early_stopping_days`
window is used only to pick when to stop boosting during training.

## Project structure

```
src/
├── config.py                  # Pydantic-validated config, loaded from config/config.yaml
├── data/
│   ├── download.py            # Kaggle download via kagglehub, with a synthetic-data fallback
│   ├── ingest.py               # Load + merge raw CSVs, dtype optimization
│   └── preprocess.py           # NaN handling, zero-sales row insertion, log1p transform
├── features/
│   ├── datetime_features.py    # Calendar + cyclical encoding
│   ├── lag_features.py         # Shift-based lag features
│   ├── rolling_stats.py        # Rolling window statistics (leakage-safe)
│   ├── exogenous.py            # Oil, holiday, earthquake features
│   ├── prophet_features.py     # Per-family Prophet decomposition
│   └── feature_pipeline.py     # Orchestrates all of the above
├── models/
│   ├── train.py                # Global + per-family LightGBM/XGBoost training
│   ├── predict.py               # Direct and recursive 16-day forecasting
│   ├── ensemble.py             # Blending strategies (average, rank, weighted)
│   └── optimizer.py            # Optuna hyperparameter search
├── evaluation/rmsle.py          # RMSLE and weighted-RMSLE metrics
└── pipeline/mlflow_pipeline.py  # End-to-end orchestrator with MLflow tracking

config/config.yaml               # All tunable parameters (features, models, evaluation, MLflow)
tests/                            # pytest suite (66 tests)
notebooks/01_eda.ipynb            # Exploratory data analysis
```

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For reproducible installs (CI/production), use the pinned lockfile instead:

```bash
pip install -r requirements-lock.txt
```

### Kaggle credentials (optional)

To pull the real dataset instead of the built-in synthetic fallback, copy `.env.example` to
`.env` and set your [Kaggle API credentials](https://www.kaggle.com/docs/api):

```bash
cp .env.example .env
# then edit .env with your KAGGLE_USERNAME and KAGGLE_KEY
```

Without credentials, `download_dataset()` automatically falls back to a small synthetic dataset
so the pipeline is runnable out of the box — every MLflow run is tagged `data_source=dummy` in
that case, so a fallback run can never be mistaken for a real result.

## Usage

Run the full pipeline (download → features → train → evaluate, tracked in MLflow):

```bash
python -m src.pipeline.mlflow_pipeline
```

Inspect experiment results:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

All parameters (lags, rolling windows, model hyperparameters, holdout sizes, Optuna trials,
MLflow experiment name) live in [`config/config.yaml`](config/config.yaml).

### Docker

```bash
docker build -t demand-forecasting .
docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/mlruns:/app/mlruns" demand-forecasting
```

## Development

```bash
pytest tests/ -q              # 66 tests
ruff check src tests          # lint
black --check src tests       # format check
mypy src                       # type check
pre-commit install             # run all of the above automatically on commit
```

All four checks run in CI on every push and pull request to `main`.

## Skills demonstrated

- Leakage-safe feature engineering for temporal data (shifted rolling windows, date-based splits)
- Hybrid Prophet + gradient boosting architecture
- Business-aware loss function selection (weighted RMSLE)
- Config-driven, MLflow-tracked ML pipeline with CI/type-checking/pre-commit enforcement

## License

[MIT](LICENSE)
