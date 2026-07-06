"""Optuna hyperparameter optimization for LightGBM and XGBoost."""

import logging

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)


def _get_lgbm_params(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "num_leaves": trial.suggest_int("num_leaves", 16, 256),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 10.0, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample_freq": trial.suggest_int("subsample_freq", 0, 10),
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }


def _get_xgb_params(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 10.0, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 0,
    }


_MODEL_REGISTRY = {
    "lightgbm": (_get_lgbm_params, "lightgbm"),
    "xgboost": (_get_xgb_params, "xgboost"),
}


def optimize_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "lightgbm",
    n_trials: int = 50,
    cv_folds: int = 5,
    timeout: int = 3600,
    direction: str = "minimize",
    early_stopping_rounds: int = 50,
) -> tuple[dict, float]:
    if model_type not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type: {model_type}. Supported: {list(_MODEL_REGISTRY)}"
        )

    param_fn, lib_name = _MODEL_REGISTRY[model_type]
    if lib_name == "lightgbm":
        import lightgbm as lgb
    else:
        import xgboost as xgb

    tscv = TimeSeriesSplit(n_splits=cv_folds)

    def objective(trial: optuna.Trial) -> float:
        params = param_fn(trial)
        cv_scores = []

        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            # Model creation and fit are kept in the same branch (rather than
            # two separate `if lib_name == "lightgbm"` checks) so each
            # branch's `model` has one concrete type end-to-end, instead of
            # a LGBMRegressor | XGBRegressor union whose .fit() kwargs would
            # otherwise have to satisfy both APIs at once.
            if lib_name == "lightgbm":
                lgbm_model = lgb.LGBMRegressor(**params)
                lgbm_model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_val, y_val)],
                    eval_metric="rmse",
                    callbacks=[
                        lgb.early_stopping(early_stopping_rounds),
                        lgb.log_evaluation(0),
                    ],
                )
                model = lgbm_model
            else:
                xgb_model = xgb.XGBRegressor(**params)
                xgb_model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
                model = xgb_model

            preds = model.predict(X_val)
            score = float(np.sqrt(np.mean((y_val - preds) ** 2)))
            cv_scores.append(score)

        return float(np.mean(cv_scores))

    study = optuna.create_study(
        direction=direction,
        sampler=TPESampler(seed=42),
        study_name=f"{model_type}_optimization",
    )

    logger.info(
        "Starting Optuna optimization (%s) with %d trials...", model_type, n_trials
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    logger.info(
        "Best trial: score=%.6f, params=%s", study.best_value, study.best_params
    )
    return study.best_params, study.best_value
