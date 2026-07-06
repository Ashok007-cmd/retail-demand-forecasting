"""Tests for ensemble blending strategies."""

import numpy as np
import pandas as pd
import pytest

from src.models.ensemble import (
    simple_average,
    weighted_average,
    rank_blend,
    blend_global_and_family,
)


@pytest.fixture
def sample_predictions() -> list[pd.DataFrame]:
    base = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=5),
            "store_nbr": [1] * 5,
            "item_nbr": [1] * 5,
        }
    )
    pred_a = base.copy()
    pred_a["sales_pred"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    pred_b = base.copy()
    pred_b["sales_pred"] = [1.5, 2.5, 3.5, 4.5, 5.5]
    return [pred_a, pred_b]


def test_simple_average(sample_predictions):
    result = simple_average(sample_predictions)
    assert list(result.columns) == ["date", "store_nbr", "item_nbr", "sales_pred"]
    assert len(result) == 5
    expected = np.array([1.25, 2.25, 3.25, 4.25, 5.25])
    np.testing.assert_array_almost_equal(result["sales_pred"].values, expected)


def test_simple_average_custom_col(sample_predictions):
    for df in sample_predictions:
        df["custom_col"] = df["sales_pred"] * 2
    result = simple_average(sample_predictions, weight_col="custom_col")
    expected = np.array([2.5, 4.5, 6.5, 8.5, 10.5])
    np.testing.assert_array_almost_equal(result["sales_pred"].values, expected)


def test_weighted_average(sample_predictions):
    result = weighted_average(sample_predictions, weights=[0.3, 0.7])
    expected = 0.3 * np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + 0.7 * np.array(
        [1.5, 2.5, 3.5, 4.5, 5.5]
    )
    np.testing.assert_array_almost_equal(result["sales_pred"].values, expected)


def test_weighted_average_unequal(sample_predictions):
    result = weighted_average(sample_predictions, weights=[1.0, 3.0])
    expected = 0.25 * np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + 0.75 * np.array(
        [1.5, 2.5, 3.5, 4.5, 5.5]
    )
    np.testing.assert_array_almost_equal(result["sales_pred"].values, expected)


def test_rank_blend(sample_predictions):
    result = rank_blend(sample_predictions)
    assert len(result) == 5
    assert result["sales_pred"].notna().all()
    assert result["sales_pred"].between(0, 5.5).all()


def test_single_prediction():
    pred = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=3),
            "store_nbr": [1] * 3,
            "item_nbr": [1] * 3,
            "sales_pred": [10.0, 20.0, 30.0],
        }
    )
    result = simple_average([pred])
    np.testing.assert_array_almost_equal(
        result["sales_pred"].values, [10.0, 20.0, 30.0]
    )


def test_blend_global_and_family():
    global_pred = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=3),
            "store_nbr": [1] * 3,
            "item_nbr": [1] * 3,
            "sales_pred": [10.0, 20.0, 30.0],
        }
    )
    family_pred = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=3),
            "store_nbr": [1] * 3,
            "item_nbr": [1] * 3,
            "sales_pred": [12.0, 18.0, 28.0],
        }
    )
    result = blend_global_and_family(
        global_pred, family_pred, global_weight=0.4, family_weight=0.6
    )
    expected = 0.4 * np.array([10.0, 20.0, 30.0]) + 0.6 * np.array([12.0, 18.0, 28.0])
    np.testing.assert_array_almost_equal(result["sales_pred"].values, expected)


def test_blend_default_weights():
    global_pred = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=2),
            "store_nbr": [1] * 2,
            "item_nbr": [1] * 2,
            "sales_pred": [10.0, 20.0],
        }
    )
    family_pred = pd.DataFrame(
        {
            "date": pd.date_range("2015-03-01", periods=2),
            "store_nbr": [1] * 2,
            "item_nbr": [1] * 2,
            "sales_pred": [15.0, 25.0],
        }
    )
    result = blend_global_and_family(global_pred, family_pred)
    expected = 0.3 * np.array([10.0, 20.0]) + 0.7 * np.array([15.0, 25.0])
    np.testing.assert_array_almost_equal(result["sales_pred"].values, expected)
