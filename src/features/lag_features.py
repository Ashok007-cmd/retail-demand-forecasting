"""Lag feature engineering for time-series forecasting."""

import logging
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


def create_lag_features(
    df: pd.DataFrame,
    column: str = "sales_log1p",
    lags: Sequence[int] = (1, 2, 3, 7, 14, 21, 28, 35, 42, 49, 56, 63, 364, 371, 728),
    groupby_cols: Sequence[str] = ("store_nbr", "item_nbr"),
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(list(groupby_cols) + ["date"])

    for lag in lags:
        col_name = f"{column}_lag_{lag}"
        df[col_name] = df.groupby(list(groupby_cols))[column].shift(lag)

    logger.info("Created %d lag features from column '%s'", len(lags), column)
    return df


def create_onpromotion_lag_features(
    df: pd.DataFrame,
    lags: Sequence[int] = (1, 7, 14, 28),
    groupby_cols: Sequence[str] = ("store_nbr", "item_nbr"),
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(list(groupby_cols) + ["date"])

    for lag in lags:
        col_name = f"onpromotion_lag_{lag}"
        df[col_name] = df.groupby(list(groupby_cols))["onpromotion"].shift(lag)

    logger.info("Created %d onpromotion lag features", len(lags))
    return df
