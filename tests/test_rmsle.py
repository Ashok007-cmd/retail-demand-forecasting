"""Tests for RMSLE evaluation."""

import numpy as np

from src.evaluation.rmsle import (
    rmsle,
    rmsle_from_log,
    weighted_rmsle,
    evaluate_predictions,
    pseudo_rmsle_submission_scorer,
)


def test_rmsle_identical():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert rmsle(y_true, y_pred) == 0.0


def test_rmsle_perfect_log():
    y_true = np.log1p(np.array([0.0, 5.0, 10.0, 15.0]))
    y_pred = np.log1p(np.array([0.0, 5.0, 10.0, 15.0]))
    assert rmsle_from_log(y_true, y_pred) == 0.0


def test_rmsle_symmetric():
    y_true = np.array([1.0, 10.0, 100.0])
    y_pred = np.array([10.0, 100.0, 1000.0])
    score = rmsle(y_true, y_pred)
    assert score > 0
    assert isinstance(score, float)


def test_rmsle_negative_clipped():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([-1.0, 2.0, 3.0])
    score = rmsle(y_true, y_pred)
    assert score > 0
    assert not np.isnan(score)


def test_weighted_rmsle():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 20.0, 30.0])
    weights = np.array([1.0, 0.5, 1.0])
    score = weighted_rmsle(y_true, y_pred, weights)
    assert score > 0


def test_weighted_rmsle_perishable():
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([12.0, 22.0])
    weights = np.array([1.25, 1.0])
    score = weighted_rmsle(y_true, y_pred, weights)
    assert score > 0


def test_evaluate_predictions():
    y_true = np.log1p(np.array([0.0, 5.0, 10.0]))
    y_pred = np.log1p(np.array([0.5, 5.5, 9.5]))
    score = evaluate_predictions(y_true, y_pred)
    assert score > 0


def test_submission_scorer():
    y_true = np.array([0.0, 1.0, 2.0, 3.0])
    y_pred = np.array([0.1, 1.1, 1.9, 3.1])
    score = pseudo_rmsle_submission_scorer(None, y_true, y_pred)
    assert score > 0


def test_all_zero():
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([0.0, 0.0, 0.0])
    assert rmsle(y_true, y_pred) == 0.0
