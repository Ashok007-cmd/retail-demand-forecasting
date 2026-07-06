"""Exogenous feature integration — oil, holidays, earthquake."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EARTHQUAKE_DATE = "2016-04-16"


def process_oil_features(
    df: pd.DataFrame, rolling_windows: list[int] | None = None
) -> pd.DataFrame:
    if rolling_windows is None:
        rolling_windows = [7, 28]

    df = df.copy()

    oil = df[["date", "dcoilwtico"]].drop_duplicates(subset="date").copy()
    oil = oil.sort_values("date")
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").bfill().ffill()

    for w in rolling_windows:
        oil[f"oil_rolling_{w}_mean"] = (
            oil["dcoilwtico"].rolling(w, min_periods=1).mean()
        )
        oil[f"oil_rolling_{w}_std"] = oil["dcoilwtico"].rolling(w, min_periods=1).std()

    oil_cols = ["date", "dcoilwtico"] + [
        c for c in oil.columns if c.startswith("oil_rolling_")
    ]
    df = df.drop(columns=["dcoilwtico"], errors="ignore")
    df = df.merge(oil[oil_cols], on="date", how="left")

    logger.info("Oil features processed with %d rolling windows", len(rolling_windows))
    return df


def process_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    holiday_type = df.get("type", pd.Series([None] * len(df), index=df.index))

    if "type" in df.columns:
        holiday_dummies = pd.get_dummies(df["type"], prefix="holiday_type")
        df = pd.concat([df, holiday_dummies], axis=1)

    df["is_holiday"] = holiday_type.notna().astype(int)

    locale = df.get("locale", pd.Series([None] * len(df), index=df.index))
    df["is_national_holiday"] = ((locale == "National") & holiday_type.notna()).astype(
        int
    )
    df["is_local_holiday"] = ((locale == "Local") & holiday_type.notna()).astype(int)
    df["is_regional_holiday"] = ((locale == "Regional") & holiday_type.notna()).astype(
        int
    )

    transferred = df.get("transferred", pd.Series([False] * len(df)))
    df["is_transferred_holiday"] = transferred.eq(True).astype(int)

    # _days_to_next_event/_days_since_last_event measure distance in *row
    # positions*, which only equals calendar days on a frame with exactly
    # one row per date. `df` here has one row per (store, item, date), so
    # the distance must be computed on a deduplicated per-date frame and
    # merged back — otherwise the "days" are actually row offsets across
    # thousands of unrelated store/item rows sharing a date.
    by_date = (
        df[["date", "is_holiday"]]
        .drop_duplicates(subset="date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    by_date["days_to_next_holiday"] = _days_to_next_event(by_date, "is_holiday")
    by_date["days_since_last_holiday"] = _days_since_last_event(by_date, "is_holiday")

    df = df.merge(
        by_date[["date", "days_to_next_holiday", "days_since_last_holiday"]],
        on="date",
        how="left",
    )

    logger.info("Holiday features processed")
    return df


def add_earthquake_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    earthquake = pd.Timestamp(EARTHQUAKE_DATE)
    df["days_since_earthquake"] = (pd.to_datetime(df["date"]) - earthquake).dt.days
    df["is_earthquake_recovery"] = (df["days_since_earthquake"] >= 0) & (
        df["days_since_earthquake"] <= 30
    )
    df["is_earthquake_recovery"] = df["is_earthquake_recovery"].astype(int)
    logger.info("Earthquake feature added (date: %s)", EARTHQUAKE_DATE)
    return df


def _days_to_next_event(df: pd.DataFrame, col: str) -> np.ndarray:
    mask = df[col].astype(bool).to_numpy()
    result = np.full(len(df), np.nan)
    if not mask.any():
        return result

    event_indices = np.where(mask)[0]
    next_event = np.searchsorted(event_indices, np.arange(len(df)), side="right")
    has_next = next_event < len(event_indices)
    result[has_next] = event_indices[next_event[has_next]] - np.where(has_next)[0]
    return result


def _days_since_last_event(df: pd.DataFrame, col: str) -> np.ndarray:
    mask = df[col].astype(bool).to_numpy()
    result = np.full(len(df), np.nan)
    if not mask.any():
        return result

    event_indices = np.where(mask)[0]
    prev_event = np.searchsorted(event_indices, np.arange(len(df)), side="left") - 1
    has_prev = prev_event >= 0
    result[has_prev] = np.where(has_prev)[0] - event_indices[prev_event[has_prev]]
    return result
