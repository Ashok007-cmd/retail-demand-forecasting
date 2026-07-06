"""Date/time decomposition and cyclical encoding features."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


_DATE_FEATURE_BUILDERS = {
    "dayofweek": lambda dates: dates.dt.dayofweek,
    "month": lambda dates: dates.dt.month,
    "weekofyear": lambda dates: dates.dt.isocalendar().week.astype(int),
    "day": lambda dates: dates.dt.day,
    "dayofyear": lambda dates: dates.dt.dayofyear,
    "quarter": lambda dates: dates.dt.quarter,
    "is_weekend": lambda dates: (dates.dt.dayofweek >= 5).astype(int),
    "is_month_start": lambda dates: (dates.dt.day == 1).astype(int),
    "is_month_end": lambda dates: dates.dt.is_month_end.astype(int),
    "is_year_start": lambda dates: (dates.dt.dayofyear == 1).astype(int),
    "is_year_end": lambda dates: dates.dt.is_year_end.astype(int),
}


def extract_date_features(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Derive calendar features from `date`.

    `columns` (from `FeaturesConfig.date_features`) selects a subset; None
    (default) creates every feature, matching the original behavior.
    """
    df = df.copy()
    dates = pd.to_datetime(df["date"])

    selected = columns if columns is not None else list(_DATE_FEATURE_BUILDERS)
    for name in selected:
        builder = _DATE_FEATURE_BUILDERS.get(name)
        if builder is not None:
            df[name] = builder(dates)

    logger.info("Extracted %d date features: %s", len(selected), selected)
    return df


def cyclical_encode(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    if columns is None:
        columns = ["dayofweek", "month", "weekofyear", "day"]

    df = df.copy()
    periods = {
        "dayofweek": 7,
        "month": 12,
        "weekofyear": 52,
        "day": 31,
        "dayofyear": 365,
        "quarter": 4,
    }

    for col in columns:
        if col in df.columns and col in periods:
            p = periods[col]
            df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / p)
            df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / p)

    logger.info("Cyclical encoding applied to: %s", columns)
    return df


def create_payday_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dates = pd.to_datetime(df["date"])

    df["is_payday"] = ((dates.dt.day == 15) | (dates.dt.is_month_end)).astype(int)

    df["days_since_payday"] = np.where(
        dates.dt.day <= 15,
        dates.dt.day - 1,
        dates.dt.day - 15,
    ).astype(int)

    logger.info("Payday features created")
    return df
