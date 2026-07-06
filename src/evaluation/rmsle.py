"""Root Mean Squared Logarithmic Error — the primary evaluation metric."""

import numpy as np
import pandas as pd


def _log1p_clip(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(values, dtype=np.float64).clip(min=0))


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((_log1p_clip(y_true) - _log1p_clip(y_pred)) ** 2)))


def rmsle_from_log(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2)))


def weighted_rmsle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    log_true = _log1p_clip(y_true)
    log_pred = _log1p_clip(y_pred)

    squared_errors = (log_true - log_pred) ** 2
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        return float(np.sqrt(np.sum(w * squared_errors)))
    return float(np.sqrt(np.mean(squared_errors)))


def rmsle_score_submission(
    y_pred_log: np.ndarray | pd.Series,
    y_true_log: np.ndarray | pd.Series,
    perishable_mask: np.ndarray | None = None,
) -> float:
    y_pred_log = np.asarray(y_pred_log, dtype=np.float64)
    y_true_log = np.asarray(y_true_log, dtype=np.float64)

    squared_errors = (y_true_log - y_pred_log) ** 2
    w = np.ones_like(squared_errors)
    if perishable_mask is not None:
        w = np.where(perishable_mask, 1.25, 1.0)
    w = w / w.sum()

    return float(np.sqrt(np.sum(w * squared_errors)))


def evaluate_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    return rmsle_from_log(y_true_log, y_pred_log)


def pseudo_rmsle_submission_scorer(
    estimator, y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    return rmsle(y_true, y_pred)
