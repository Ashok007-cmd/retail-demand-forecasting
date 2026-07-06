"""Model training — global and per-family with model registry and parallelism."""

import logging
from typing import Any, Sequence

import numpy as np
import pandas as pd

from joblib import Parallel, delayed

from src.evaluation.rmsle import rmsle_from_log

logger = logging.getLogger(__name__)

LGBM_DEFAULTS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 8,
    "num_leaves": 64,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_weight": 5,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

XGB_DEFAULTS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_weight": 5,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
}

_MODEL_FACTORY = {
    "lightgbm": ("lightgbm", LGBM_DEFAULTS),
    "xgboost": ("xgboost", XGB_DEFAULTS),
}


def _get_model(model_type: str, params: dict | None = None):
    if model_type not in _MODEL_FACTORY:
        raise ValueError(
            f"Unknown model_type: {model_type}. Supported: {list(_MODEL_FACTORY)}"
        )

    lib_name, defaults = _MODEL_FACTORY[model_type]
    # Model kwargs are genuinely heterogeneous (ints, floats, strs, None) —
    # dict[str, Any] here reflects that, rather than mypy narrowing to
    # whatever numeric type the literal defaults happen to unify to.
    merged: dict[str, Any] = dict(defaults)
    if params:
        merged.update(params)

    if lib_name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(**merged), merged, lib_name
    else:
        import xgboost as xgb

        return xgb.XGBRegressor(**merged), merged, lib_name


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    model_type: str = "lightgbm",
    params: dict | None = None,
    early_stopping_rounds: int = 50,
    **kwargs,
):
    model, merged_params, lib = _get_model(model_type, params)

    if X_val is not None and y_val is not None and len(X_val) > 0:
        if lib == "lightgbm":
            import lightgbm as lgb

            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds),
                    lgb.log_evaluation(0),
                ],
                **kwargs,
            )
        else:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                **kwargs,
            )
    else:
        model.fit(X_train, y_train, **kwargs)
    return model


def evaluate_model(model, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    preds = model.predict(X_val)
    score = rmsle_from_log(y_val, preds)
    return {"rmsle": score}


def split_by_date(
    df: pd.DataFrame, test_days: int, date_col: str = "date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/validation split: last `test_days` calendar days held out.

    A plain `df.iloc[-test_size:]` slice on a frame with many rows per date
    (one per store/item) holds out the last `test_size` *rows*, i.e. a
    fraction of a single day — not the last N days. That silently shrinks
    the holdout to near-nothing and lets the model train on data from the
    same day it's "validated" against. Splitting on the date column instead
    keeps every store/item series holding out the same calendar window.
    """
    df_sorted = df.sort_values(date_col).reset_index(drop=True)
    if df_sorted.empty:
        return df_sorted, df_sorted
    cutoff = df_sorted[date_col].max() - pd.Timedelta(days=test_days - 1)
    train_mask = df_sorted[date_col] < cutoff
    return df_sorted[train_mask].reset_index(drop=True), df_sorted[
        ~train_mask
    ].reset_index(drop=True)


def _train_and_evaluate_family(
    family: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_type: str,
    params: dict | None,
    test_size: int,
    force_single_threaded: bool = False,
):
    family_df = df[df["family"] == family].copy()
    if family_df.empty:
        logger.warning("No data for family '%s', skipping", family)
        return family, None

    train_df, val_df = split_by_date(family_df, test_size)
    if train_df.empty or val_df.empty:
        logger.warning(
            "Family '%s' too small (%d rows) for a %d-day holdout, skipping",
            family,
            len(family_df),
            test_size,
        )
        return family, None

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32, na_value=np.nan)
    y_train = train_df[target_col].to_numpy(dtype=np.float32, na_value=np.nan)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32, na_value=np.nan)
    y_val = val_df[target_col].to_numpy(dtype=np.float32, na_value=np.nan)

    effective_params = dict(params or {})
    if force_single_threaded:
        effective_params.setdefault("n_jobs", 1)

    model = train_model(X_train, y_train, X_val, y_val, model_type, effective_params)
    metrics = evaluate_model(model, X_val, y_val)
    logger.info("Family '%s' %s RMSLE: %.6f", family, model_type, metrics["rmsle"])
    return family, (model, metrics)


def train_global_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "sales_log1p",
    model_type: str = "lightgbm",
    params: dict | None = None,
    test_size: int = 30,
) -> tuple:
    train_df, val_df = split_by_date(df, test_size)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32, na_value=np.nan)
    y_train = train_df[target_col].to_numpy(dtype=np.float32, na_value=np.nan)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32, na_value=np.nan)
    y_val = val_df[target_col].to_numpy(dtype=np.float32, na_value=np.nan)

    logger.info(
        "Global model: train=%d, val=%d (%d-day holdout)",
        len(X_train),
        len(X_val),
        test_size,
    )
    model = train_model(X_train, y_train, X_val, y_val, model_type, params)
    metrics = evaluate_model(model, X_val, y_val)
    logger.info("Global %s RMSLE: %.6f", model_type, metrics["rmsle"])
    return model, metrics


def train_family_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    families: Sequence[str],
    target_col: str = "sales_log1p",
    model_type: str = "lightgbm",
    params: dict | None = None,
    test_size: int = 30,
    n_jobs: int = -1,
) -> dict[str, tuple]:
    # Families train concurrently via joblib processes; if each also spawns
    # its own multi-threaded LightGBM/XGBoost (n_jobs=-1), every process
    # fights the others for all cores. Force single-threaded models per
    # family whenever we're actually running more than one process.
    force_single_threaded = n_jobs != 1

    results = Parallel(n_jobs=n_jobs)(
        delayed(_train_and_evaluate_family)(
            family,
            df,
            feature_cols,
            target_col,
            model_type,
            params,
            test_size,
            force_single_threaded,
        )
        for family in families
    )

    models = {}
    for family, result in results:
        if result is not None:
            models[family] = result

    logger.info("Trained %d/%d family models", len(models), len(families))
    return models
