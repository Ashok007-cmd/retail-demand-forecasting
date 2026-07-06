"""Tests for the end-to-end feature pipeline orchestrator."""

import numpy as np
import pandas as pd
import pytest

from src.features.feature_pipeline import build_feature_pipeline, get_feature_columns


@pytest.fixture
def sample_df() -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", periods=60, freq="D")
    rows = []
    for store in [1, 2]:
        for item in [1, 2]:
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "store_nbr": store,
                        "item_nbr": item,
                        "family": "GROCERIES",
                        "unit_sales": max(0, np.random.poisson(5)),
                        "onpromotion": 0,
                        "dcoilwtico": 45.0,
                    }
                )
    df = pd.DataFrame(rows)
    df["sales_log1p"] = np.log1p(df["unit_sales"])
    return df.reset_index(drop=True)


def test_build_feature_pipeline_runs_end_to_end(sample_df):
    result = build_feature_pipeline(
        sample_df, lags=[1, 7], rolling_windows=[7], rolling_aggs=["mean"]
    )
    assert "sales_log1p_lag_1" in result.columns
    assert "sales_log1p_rolling_7_mean" in result.columns
    assert len(result) > 0


def test_build_feature_pipeline_skips_truncation_when_data_too_short(sample_df, caplog):
    # 60 days of data with a 728-day lag: trimming by the longest lag would
    # remove every row. The pipeline should skip the trim (with a warning)
    # rather than silently returning an empty frame.
    result = build_feature_pipeline(
        sample_df, lags=[1, 728], rolling_windows=[7], rolling_aggs=["mean"]
    )
    assert len(result) == len(sample_df)


def test_build_feature_pipeline_respects_date_features(sample_df):
    result = build_feature_pipeline(
        sample_df,
        lags=[1],
        rolling_windows=[7],
        rolling_aggs=["mean"],
        date_features=["dayofweek"],
    )
    assert "dayofweek" in result.columns
    assert "quarter" not in result.columns


def test_build_feature_pipeline_can_disable_trimming(sample_df):
    result = build_feature_pipeline(
        sample_df,
        lags=[1],
        rolling_windows=[7],
        rolling_aggs=["mean"],
        trim_incomplete_lags=False,
    )
    assert len(result) == len(sample_df)


def test_get_feature_columns_excludes_identifiers(sample_df):
    result = build_feature_pipeline(
        sample_df, lags=[1], rolling_windows=[7], rolling_aggs=["mean"]
    )
    feature_cols = get_feature_columns(result)
    assert "date" not in feature_cols
    assert "store_nbr" not in feature_cols
    assert "sales_log1p_lag_1" in feature_cols
