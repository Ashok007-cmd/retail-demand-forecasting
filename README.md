# Project 3: Advanced Time-Series Feature Engineering and Retail Demand Forecasting

**Goal:** Forecast daily unit sales across thousands of product families over a 16-day horizon to optimize retail inventory.

## Key Concepts
- Time-series → supervised learning transformation
- Gradient boosting for tabular time-series (LightGBM / XGBoost)
- Lag features, rolling window statistics, date-time decomposition
- Hybrid architecture: Prophet features + gradient boosting
- Evaluation with RMSLE (Root Mean Squared Logarithmic Error)

## Dataset
[Corporación Favorita Grocery Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) — 4.8M rows of store-level sales, promotions, holidays, oil prices.

## Feature Engineering

| Category | Description | Example |
|----------|-------------|---------|
| **Lag Features** | Previous values at specific intervals | `sales.shift(7)`, `sales.shift(28)` |
| **Rolling Statistics** | Moving aggregates to capture momentum | `rolling(14).mean()`, `rolling(7).std()` |
| **Date/Time Extraction** | Cyclical temporal indicators | `dayofweek`, `month`, `is_year_end` |
| **Exogenous Variables** | External influencing factors | Holiday flags, oil prices, promotions |

## Why Not ARIMA / LSTM?
- ARIMA is computationally prohibitive at 4.8M rows
- Gradient boosting outperforms LSTM on structured tabular time-series data
- LightGBM/XGBoost handle cross-series interactions naturally

## Evaluation: RMSLE
- Penalises proportional errors (15 vs 10 = same as 1500 vs 1000)
- Heavier penalty on under-prediction (stockouts cost more than overstock)

## Skills Demonstrated
- Advanced feature engineering for temporal data
- Hybrid Prophet + Boosting architectures
- Business-aware loss function selection
- Scalable ML on large transactional datasets
