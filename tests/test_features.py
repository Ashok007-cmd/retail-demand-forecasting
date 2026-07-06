"""Tests for feature engineering modules."""

import random

import numpy as np
import pandas as pd
import pytest

from src.features.datetime_features import (
    extract_date_features,
    cyclical_encode,
    create_payday_features,
)
from src.features.lag_features import (
    create_lag_features,
    create_onpromotion_lag_features,
)
from src.features.rolling_stats import (
    create_rolling_features,
    create_onpromotion_rolling_features,
)
from src.features.exogenous import (
    process_oil_features,
    process_holiday_features,
    add_earthquake_feature,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)

    dates = pd.date_range("2015-01-01", "2015-03-01", freq="D")
    rows = []
    for store in [1, 2]:
        for item in [1, 2]:
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "store_nbr": store,
                        "item_nbr": item,
                        "unit_sales": max(0, np.random.poisson(5)),
                        "onpromotion": random.randint(0, 5),
                        "family": "GROCERIES",
                    }
                )
    df = pd.DataFrame(rows)
    df["sales_log1p"] = np.log1p(df["unit_sales"])
    return df.reset_index(drop=True)


def test_extract_date_features(sample_df):
    result = extract_date_features(sample_df)
    assert "dayofweek" in result.columns
    assert "month" in result.columns
    assert "weekofyear" in result.columns
    assert "day" in result.columns
    assert "quarter" in result.columns
    assert "is_weekend" in result.columns
    assert result["is_weekend"].dtype == int


def test_extract_date_features_respects_column_selection(sample_df):
    result = extract_date_features(sample_df, columns=["dayofweek", "is_weekend"])
    assert "dayofweek" in result.columns
    assert "is_weekend" in result.columns
    assert "month" not in result.columns
    assert "quarter" not in result.columns


def test_cyclical_encode(sample_df):
    df = extract_date_features(sample_df)
    result = cyclical_encode(df, ["dayofweek", "month"])
    assert "dayofweek_sin" in result.columns
    assert "dayofweek_cos" in result.columns
    assert "month_sin" in result.columns
    assert "month_cos" in result.columns


def test_create_payday_features(sample_df):
    result = create_payday_features(sample_df)
    assert "is_payday" in result.columns
    assert "days_since_payday" in result.columns


def test_lag_features(sample_df):
    df_sorted = sample_df.sort_values(["store_nbr", "item_nbr", "date"])
    result = create_lag_features(
        df_sorted,
        column="sales_log1p",
        lags=[1, 7],
        groupby_cols=("store_nbr", "item_nbr"),
    )
    assert "sales_log1p_lag_1" in result.columns
    assert "sales_log1p_lag_7" in result.columns
    assert result["sales_log1p_lag_1"].notna().sum() > 0


def test_onpromotion_lag(sample_df):
    df_sorted = sample_df.sort_values(["store_nbr", "item_nbr", "date"])
    result = create_onpromotion_lag_features(df_sorted)
    assert "onpromotion_lag_1" in result.columns
    assert result["onpromotion_lag_1"].notna().sum() > 0


def test_rolling_features(sample_df):
    df_sorted = sample_df.sort_values(["store_nbr", "item_nbr", "date"])
    result = create_rolling_features(
        df_sorted,
        column="unit_sales",
        windows=[7, 14],
        aggs=["mean", "std"],
        groupby_cols=("store_nbr", "item_nbr"),
    )
    assert "unit_sales_rolling_7_mean" in result.columns
    assert "unit_sales_rolling_14_mean" in result.columns
    assert result["unit_sales_rolling_7_mean"].notna().sum() > 0


def test_rolling_features_excludes_current_row():
    # Regression test: rolling stats over the target column must not include
    # the current row's own value, or the feature leaks the answer.
    df = pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=5, freq="D"),
            "store_nbr": [1] * 5,
            "item_nbr": [1] * 5,
            "sales_log1p": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    result = create_rolling_features(
        df,
        column="sales_log1p",
        windows=[2],
        aggs=["mean"],
        groupby_cols=("store_nbr", "item_nbr"),
        min_periods=1,
    )
    # Row 3 (value=40) with a shifted 2-window mean should average the two
    # prior values (20, 30) = 25, never touching its own value (40).
    row = result[result["sales_log1p"] == 40.0].iloc[0]
    assert row["sales_log1p_rolling_2_mean"] == 25.0


def test_onpromotion_rolling(sample_df):
    df_sorted = sample_df.sort_values(["store_nbr", "item_nbr", "date"])
    result = create_onpromotion_rolling_features(df_sorted, windows=[7, 14])
    assert "onpromotion_rolling_7_mean" in result.columns
    assert result["onpromotion_rolling_7_mean"].notna().sum() > 0


def test_oil_features(sample_df):
    oil_dates = pd.date_range("2015-01-01", "2015-03-01", freq="D")
    oil_df = pd.DataFrame(
        {"date": oil_dates, "dcoilwtico": np.random.uniform(30, 50, len(oil_dates))}
    )
    oil_df.loc[oil_df.sample(frac=0.2).index, "dcoilwtico"] = np.nan
    df = sample_df.merge(oil_df, on="date", how="left")
    result = process_oil_features(df)
    assert "dcoilwtico" in result.columns
    assert result["dcoilwtico"].notna().sum() > 0


def test_holiday_features(sample_df):
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-01-01", "2015-02-14"]),
            "type": ["Holiday", "Event"],
            "locale": ["National", "Local"],
            "locale_name": ["New Year", "Valentine"],
            "transferred": [False, False],
            "description": ["test", "test"],
        }
    )
    df = sample_df.merge(holidays, on="date", how="left")
    result = process_holiday_features(df)
    assert "is_holiday" in result.columns


def test_holiday_distance_is_calendar_days_not_row_offset():
    # Regression test: df has multiple rows per date (one per store/item),
    # so days_to_next/since_last_holiday must be computed per unique date,
    # not as a row-position offset across the whole (denser) frame.
    dates = pd.date_range("2015-01-01", "2015-01-10", freq="D")
    rows = []
    for store in [1, 2, 3]:  # 3 rows per date
        for date in dates:
            rows.append({"date": date, "store_nbr": store, "item_nbr": 1})
    df = pd.DataFrame(rows)

    holidays = pd.DataFrame({"date": [pd.Timestamp("2015-01-05")], "type": ["Holiday"]})
    df = df.merge(holidays, on="date", how="left")

    result = process_holiday_features(df)

    jan_3 = result[result["date"] == "2015-01-03"]
    assert (jan_3["days_to_next_holiday"] == 2).all()

    jan_7 = result[result["date"] == "2015-01-07"]
    assert (jan_7["days_since_last_holiday"] == 2).all()


def test_earthquake_feature(sample_df):
    result = add_earthquake_feature(sample_df)
    assert "is_earthquake_recovery" in result.columns
    assert "days_since_earthquake" in result.columns
