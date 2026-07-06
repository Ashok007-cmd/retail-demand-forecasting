"""Tests for Optuna hyperparameter optimization."""

import numpy as np
import pytest

from src.models.optimizer import optimize_hyperparameters


@pytest.fixture
def sample_data() -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 4).astype(np.float32)
    y = np.random.randn(n).astype(np.float32)
    return X, y


def test_optimize_hyperparameters_lightgbm(sample_data):
    X, y = sample_data
    best_params, best_value = optimize_hyperparameters(
        X, y, model_type="lightgbm", n_trials=2, cv_folds=2, timeout=60
    )
    assert isinstance(best_params, dict)
    assert isinstance(best_value, float)
    assert best_value >= 0


def test_optimize_hyperparameters_xgboost(sample_data):
    X, y = sample_data
    best_params, best_value = optimize_hyperparameters(
        X, y, model_type="xgboost", n_trials=2, cv_folds=2, timeout=60
    )
    assert isinstance(best_params, dict)
    assert isinstance(best_value, float)
    assert best_value >= 0


def test_optimize_hyperparameters_unknown_model_type(sample_data):
    X, y = sample_data
    with pytest.raises(ValueError, match="Unknown model_type"):
        optimize_hyperparameters(X, y, model_type="nonexistent")
