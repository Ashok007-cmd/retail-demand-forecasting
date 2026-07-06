"""Rolling window statistics for time-series features."""

import logging
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


def create_rolling_features(
    df: pd.DataFrame,
    column: str = "sales_log1p",
    windows: Sequence[int] = (7, 14, 28, 60),
    aggs: Sequence[str] = ("mean", "std", "min", "max"),
    groupby_cols: Sequence[str] = ("store_nbr", "item_nbr"),
    min_periods: int | None = None,
    shift: int = 1,
) -> pd.DataFrame:
    """Rolling stats of `column`, shifted by `shift` days before windowing.

    `shift=1` (default) excludes the current row's own value from its
    rolling window. Without it, a rolling stat over the target column
    (e.g. sales_log1p) would leak the current day's answer into its own
    feature — a value that isn't actually known yet at prediction time.
    """
    df = df.copy()
    df = df.sort_values(list(groupby_cols) + ["date"])

    # Shift once per column and reuse it for every window x agg combination,
    # instead of re-shifting inside each of the (windows * aggs) lambdas below.
    shifted_col = f"__{column}_shifted"
    df[shifted_col] = df.groupby(list(groupby_cols))[column].shift(shift)
    shifted_grouped = df.groupby(list(groupby_cols))[shifted_col]

    for w in windows:
        for agg in aggs:
            col_name = f"{column}_rolling_{w}_{agg}"
            df[col_name] = shifted_grouped.transform(
                lambda x, agg=agg: x.rolling(w, min_periods=min_periods).agg(agg)
            )

    df = df.drop(columns=[shifted_col])

    logger.info(
        "Created rolling features: %d windows x %d aggs (shift=%d)",
        len(windows),
        len(aggs),
        shift,
    )
    return df


def create_onpromotion_rolling_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (7, 14, 28),
    groupby_cols: Sequence[str] = ("store_nbr", "item_nbr"),
) -> pd.DataFrame:
    df = df.copy()
    grouped = df.groupby(list(groupby_cols))["onpromotion"]

    for w in windows:
        col_name = f"onpromotion_rolling_{w}_mean"
        df[col_name] = grouped.transform(lambda x: x.rolling(w, min_periods=1).mean())

    logger.info("Created %d onpromotion rolling features", len(windows))
    return df
