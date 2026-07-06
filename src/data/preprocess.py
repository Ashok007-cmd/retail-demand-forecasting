"""Preprocessing: NaN handling, zero-sales insertion, log1p transform."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def handle_onpromotion_nan(df: pd.DataFrame) -> pd.DataFrame:
    onpromotion_nan_pct = df["onpromotion"].isna().mean()
    logger.info("onpromotion NaN rate: %.2f%%", onpromotion_nan_pct * 100)

    if onpromotion_nan_pct > 0:
        nan_year_range = df.loc[df["onpromotion"].isna(), "date"].agg(["min", "max"])
        logger.info(
            "onpromotion NaN date range: %s to %s",
            nan_year_range["min"],
            nan_year_range["max"],
        )

    df["onpromotion"] = df["onpromotion"].fillna(0).clip(lower=0)
    return df


def insert_zero_sales_rows(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Inserting zero-sales rows for missing store-item-date combos...")

    all_dates = df["date"].unique()
    all_store_items = df[["store_nbr", "item_nbr"]].drop_duplicates()

    # Create a MultiIndex of all valid combinations
    full_idx_frame = all_store_items.merge(
        pd.DataFrame({"date": all_dates}), how="cross"
    )
    full_idx = pd.MultiIndex.from_frame(full_idx_frame)

    # Set index and reindex (allocates once, much faster than merge + concat)
    df_indexed = df.set_index(["store_nbr", "item_nbr", "date"])

    initial_len = len(df_indexed)
    df_reindexed = df_indexed.reindex(full_idx)

    # Fill only the newly created rows (where target columns are NaN)
    df_reindexed["unit_sales"] = df_reindexed["unit_sales"].fillna(0.0)
    df_reindexed["onpromotion"] = df_reindexed["onpromotion"].fillna(0.0)

    # Forward fill static features if they exist (like family, cluster, etc)
    static_cols = df_indexed.columns.difference(["unit_sales", "onpromotion"])
    for col in static_cols:
        # We can group by store and item to ffill/bfill static columns that shouldn't be NaN
        df_reindexed[col] = (
            df_reindexed.groupby(["store_nbr", "item_nbr"])[col].ffill().bfill()
        )

    df_out = df_reindexed.reset_index()
    logger.info("Inserted %d zero-sales rows", len(df_out) - initial_len)

    return df_out


def log1p_transform(df: pd.DataFrame) -> pd.DataFrame:
    df["sales_log1p"] = np.log1p(df["unit_sales"].clip(lower=0))
    return df


def inverse_log1p_transform(series: pd.Series | np.ndarray) -> np.ndarray:
    return np.expm1(series)


def truncate_early_dates(df: pd.DataFrame, min_lag: int = 63) -> pd.DataFrame:
    earliest_date = df["date"].min()
    cutoff = df["date"] > earliest_date + pd.Timedelta(days=min_lag)
    n_truncated = (~cutoff).sum()
    if n_truncated:
        logger.info(
            "Truncating %d rows from first %d days (lag buffer)", n_truncated, min_lag
        )
        df = df[cutoff].copy()
    return df


def add_weight_column(df: pd.DataFrame) -> pd.DataFrame:
    df["weight"] = np.where(
        df.get("perishable", pd.Series([0] * len(df))) == 1, 1.25, 1.0
    )
    return df


def preprocess_data(df: pd.DataFrame, insert_zeros: bool = True) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(df)}")
    required_cols = {"date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df.copy()
    df = handle_onpromotion_nan(df)
    if insert_zeros:
        df = insert_zero_sales_rows(df)
    df = log1p_transform(df)
    df = add_weight_column(df)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_nbr", "item_nbr", "date"]).reset_index(drop=True)
    logger.info("Preprocessed shape: %s", df.shape)
    return df
