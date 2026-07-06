"""Tests for prediction module."""

import numpy as np
import pandas as pd
import pytest

from src.models.predict import (
    predict_direct,
    predict_direct_simple,
    predict_recursive,
    _parse_lag_period,
)
from src.models.train import train_model


@pytest.fixture
def sample_model_and_data() -> tuple:
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 3).astype(np.float32)
    y = np.log1p(np.abs(np.random.randn(n) * 10 + 5).astype(np.float32))
    split = n // 2

    model = train_model(
        X[:split],
        y[:split],
        X[split:],
        y[split:],
        model_type="lightgbm",
        params={"n_estimators": 10},
    )
    X_test = X[split:]
    y_test = y[split:]
    return model, X_test, y_test


@pytest.fixture
def sample_dfs() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", "2015-02-15", freq="D")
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
                        "sales_log1p": 0.0,
                        "feat_1": np.random.randn(),
                        "feat_2": np.random.randn(),
                        "sales_log1p_lag_1": np.random.randn(),
                        "sales_log1p_lag_7": np.random.randn(),
                    }
                )
    df = pd.DataFrame(rows)
    df["sales_log1p"] = np.log1p(df["unit_sales"])

    df_sorted = df.sort_values(["store_nbr", "item_nbr", "date"]).reset_index(drop=True)
    split = len(df_sorted) - 16
    df_history = df_sorted.iloc[:split]
    df_future = df_sorted.iloc[split:]
    feature_cols = ["feat_1", "feat_2", "sales_log1p_lag_1", "sales_log1p_lag_7"]
    return df_history, df_future, feature_cols


def test_parse_lag_period():
    assert _parse_lag_period("sales_log1p_lag_1") == 1
    assert _parse_lag_period("sales_log1p_lag_364") == 364
    assert _parse_lag_period("feat_1") is None


def test_predict_direct(sample_model_and_data):
    model, X_test, _ = sample_model_and_data
    preds = predict_direct(model, X_test)
    assert len(preds) == len(X_test)
    assert np.isfinite(preds).all()


def test_predict_direct_simple_global(sample_model_and_data):
    model, _, _ = sample_model_and_data
    np.random.seed(42)
    test_df = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=10),
            "store_nbr": [1] * 10,
            "item_nbr": [1] * 10,
            "feat_1": np.random.randn(10),
            "feat_2": np.random.randn(10),
            "feat_3": np.random.randn(10),
        }
    )
    result = predict_direct_simple(
        {"global": model},
        test_df,
        feature_cols=["feat_1", "feat_2", "feat_3"],
        strategy="global",
    )
    assert "sales_pred_log1p" in result.columns
    assert "sales_pred" in result.columns
    assert len(result) == 10


def test_predict_direct_simple_missing_global():
    with pytest.raises(ValueError, match="Global model not found"):
        predict_direct_simple({}, pd.DataFrame(), [], strategy="global")


def test_predict_direct_simple_per_family(sample_model_and_data):
    model, _, _ = sample_model_and_data
    np.random.seed(42)
    test_df = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=10),
            "store_nbr": [1] * 10,
            "item_nbr": [1] * 10,
            "family": ["GROCERIES"] * 5 + ["BEVERAGES"] * 5,
            "feat_1": np.random.randn(10),
            "feat_2": np.random.randn(10),
            "feat_3": np.random.randn(10),
        }
    )
    result = predict_direct_simple(
        {"GROCERIES": model, "BEVERAGES": model},
        test_df,
        feature_cols=["feat_1", "feat_2", "feat_3"],
        strategy="per_family",
    )
    assert len(result) == 10


def test_predict_direct_simple_unknown_strategy(sample_model_and_data):
    model, _, _ = sample_model_and_data
    with pytest.raises(ValueError, match="Unknown strategy"):
        predict_direct_simple({"global": model}, pd.DataFrame(), [], strategy="invalid")


def test_predict_recursive(sample_dfs):
    df_history, df_future, feature_cols = sample_dfs
    X_train = df_history[feature_cols].values.astype(np.float32)
    y_train = df_history["sales_log1p"].values
    model = train_model(
        X_train, y_train, model_type="lightgbm", params={"n_estimators": 10}
    )

    lag_cols = ["sales_log1p_lag_1", "sales_log1p_lag_7"]
    result = predict_recursive(
        model,
        df_history,
        df_future,
        feature_cols,
        lag_cols=lag_cols,
        horizon=16,
    )
    assert "sales_pred_log1p" in result.columns
    assert "sales_pred" in result.columns
    assert len(result) > 0
