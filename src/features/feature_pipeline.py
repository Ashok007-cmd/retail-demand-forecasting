"""Orchestrates all feature engineering transforms into a single pipeline."""

import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.features.lag_features import (
    create_lag_features,
    create_onpromotion_lag_features,
)
from src.features.rolling_stats import (
    create_rolling_features,
    create_onpromotion_rolling_features,
)
from src.features.datetime_features import (
    extract_date_features,
    cyclical_encode,
    create_payday_features,
)
from src.features.exogenous import (
    process_oil_features,
    process_holiday_features,
    add_earthquake_feature,
)
from src.data.preprocess import truncate_early_dates

logger = logging.getLogger(__name__)


def build_feature_pipeline(
    df: pd.DataFrame,
    lags: Sequence[int] = (1, 2, 3, 7, 14, 21, 28, 35, 42, 49, 56, 63, 364, 371, 728),
    rolling_windows: Sequence[int] = (7, 14, 28, 60),
    rolling_aggs: Sequence[str] = ("mean", "std", "min", "max"),
    cyclical_cols: list[str] | None = None,
    oil_windows: list[int] | None = None,
    date_features: list[str] | None = None,
    groupby_cols: Sequence[str] = ("store_nbr", "item_nbr"),
    include_prophet: bool = False,
    trim_incomplete_lags: bool = True,
) -> pd.DataFrame:
    df = df.copy()

    logger.info("Starting feature pipeline on shape %s", df.shape)

    df = extract_date_features(df, date_features)
    df = cyclical_encode(df, cyclical_cols)
    df = create_payday_features(df)

    df = process_oil_features(df, oil_windows)
    df = process_holiday_features(df)
    df = add_earthquake_feature(df)

    df = create_lag_features(
        df, column="sales_log1p", lags=lags, groupby_cols=groupby_cols
    )
    df = create_onpromotion_lag_features(df, groupby_cols=groupby_cols)

    df = create_rolling_features(
        df,
        column="sales_log1p",
        windows=rolling_windows,
        aggs=rolling_aggs,
        groupby_cols=groupby_cols,
    )
    df = create_onpromotion_rolling_features(
        df, windows=[w for w in rolling_windows if w <= 28], groupby_cols=groupby_cols
    )

    if trim_incomplete_lags and lags:
        # The longest lags (e.g. 364-728 days) are structurally NaN for each
        # series' first N days. Trim those rows now rather than leaving
        # thousands of guaranteed-NaN feature rows for training to trip over.
        # Guard against trimming everything on a dataset shorter than the
        # longest lag (e.g. a small local/dev sample) — skip with a warning
        # instead of silently emptying the frame.
        max_lag = max(lags)
        span_days = (df["date"].max() - df["date"].min()).days
        if span_days > max_lag:
            df = truncate_early_dates(df, min_lag=max_lag)
        else:
            logger.warning(
                "Skipping truncate_early_dates: data spans only %d days, "
                "not longer than the largest lag (%d) — trimming would drop everything.",
                span_days,
                max_lag,
            )

    drop_cols = ["id", "description", "locale_name"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    logger.info("Feature pipeline complete. Final shape: %s", df.shape)
    return df


def save_features(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Features saved to %s", path)


def load_features(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    logger.info("Loading features from %s", path)
    return pd.read_parquet(path)


def get_feature_columns(
    df: pd.DataFrame, exclude_cols: Sequence[str] | None = None
) -> list[str]:
    if exclude_cols is None:
        exclude_cols = [
            "id",
            "date",
            "unit_sales",
            "sales_log1p",
            "store_nbr",
            "item_nbr",
            "family",
            "city",
            "state",
            "type",
            "cluster",
            "class",
            "perishable",
            "locale",
            "transferred",
            "description",
            "locale_name",
        ]
    return [c for c in df.columns if c not in set(exclude_cols)]
