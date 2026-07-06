"""Tests for model training module."""

import numpy as np
import pandas as pd
import pytest

from src.models.train import (
    train_model,
    evaluate_model,
    train_global_model,
    train_family_models,
    split_by_date,
    _MODEL_FACTORY,
)


@pytest.fixture
def sample_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 5).astype(np.float32)
    y = np.log1p(np.abs(np.random.randn(n) * 10 + 5).astype(np.float32))
    split = n - 30
    return X[:split], y[:split], X[split:], y[split:]


@pytest.fixture
def sample_df() -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", "2015-03-15", freq="D")
    rows = []
    for family in ["GROCERIES", "BEVERAGES"]:
        for store in [1, 2]:
            for item in [1, 2]:
                for date in dates:
                    rows.append(
                        {
                            "date": date,
                            "store_nbr": store,
                            "item_nbr": item,
                            "family": family,
                            "unit_sales": max(0, np.random.poisson(5)),
                            "onpromotion": np.random.randint(0, 5),
                            "sales_log1p": 0.0,
                        }
                    )
    df = pd.DataFrame(rows)
    df["sales_log1p"] = np.log1p(df["unit_sales"])
    df["feat_1"] = np.random.randn(len(df))
    df["feat_2"] = np.random.randn(len(df))
    df["feat_3"] = np.random.randn(len(df))
    return df.reset_index(drop=True)


def test_split_by_date_holds_out_calendar_days_not_rows():
    # Regression test: with many rows per date (one per store/item), the
    # split must hold out the last N *days*, not the last N *rows* (which
    # would be a sliver of a single day).
    dates = pd.date_range("2015-01-01", periods=20, freq="D")
    rows = [{"date": d, "store_nbr": s} for d in dates for s in [1, 2, 3, 4, 5]]
    df = pd.DataFrame(rows)

    train_df, val_df = split_by_date(df, test_days=5)

    assert val_df["date"].nunique() == 5
    assert val_df["date"].min() == dates[-5]
    assert train_df["date"].max() < val_df["date"].min()
    assert len(val_df) == 5 * 5


def test_model_factory_lightgbm():
    assert "lightgbm" in _MODEL_FACTORY
    lib, defaults = _MODEL_FACTORY["lightgbm"]
    assert lib == "lightgbm"
    assert "n_estimators" in defaults
    assert "random_state" in defaults


def test_model_factory_xgboost():
    assert "xgboost" in _MODEL_FACTORY
    lib, defaults = _MODEL_FACTORY["xgboost"]
    assert lib == "xgboost"
    assert "n_estimators" in defaults
    assert "random_state" in defaults


def test_unknown_model_type():
    with pytest.raises(ValueError, match="Unknown model_type"):
        train_model(None, None, model_type="nonexistent")


def test_train_model_lightgbm(sample_data):
    X_train, y_train, X_val, y_val = sample_data
    model = train_model(X_train, y_train, X_val, y_val, model_type="lightgbm")
    preds = model.predict(X_val)
    assert len(preds) == len(y_val)
    assert np.isfinite(preds).all()


def test_train_model_xgboost(sample_data):
    X_train, y_train, X_val, y_val = sample_data
    model = train_model(X_train, y_train, X_val, y_val, model_type="xgboost")
    preds = model.predict(X_val)
    assert len(preds) == len(y_val)
    assert np.isfinite(preds).all()


def test_train_model_custom_params(sample_data):
    X_train, y_train, X_val, y_val = sample_data
    model = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        model_type="lightgbm",
        params={"n_estimators": 10},
    )
    preds = model.predict(X_val)
    assert len(preds) == len(y_val)


def test_train_model_no_validation(sample_data):
    X_train, y_train, _, _ = sample_data
    model = train_model(
        X_train, y_train, model_type="lightgbm", params={"n_estimators": 10}
    )
    preds = model.predict(X_train[:5])
    assert len(preds) == 5


def test_evaluate_model(sample_data):
    _, _, X_val, y_val = sample_data
    from src.models.train import train_model

    model = train_model(
        *sample_data, model_type="lightgbm", params={"n_estimators": 10}
    )
    metrics = evaluate_model(model, X_val, y_val)
    assert "rmsle" in metrics
    assert isinstance(metrics["rmsle"], float)
    assert metrics["rmsle"] >= 0


def test_train_global_model(sample_df):
    feature_cols = ["feat_1", "feat_2", "feat_3"]
    model, metrics = train_global_model(
        sample_df,
        feature_cols,
        target_col="sales_log1p",
        model_type="lightgbm",
        params={"n_estimators": 10},
        test_size=10,
    )
    assert "rmsle" in metrics
    assert isinstance(metrics["rmsle"], float)


def test_train_family_models(sample_df):
    feature_cols = ["feat_1", "feat_2", "feat_3"]
    families = sample_df["family"].unique().tolist()
    models = train_family_models(
        sample_df,
        feature_cols,
        families,
        target_col="sales_log1p",
        model_type="lightgbm",
        params={"n_estimators": 10},
        test_size=10,
        n_jobs=1,
    )
    assert len(models) <= len(families)
    for family, (model, metrics) in models.items():
        assert "rmsle" in metrics
        assert isinstance(metrics["rmsle"], float)
