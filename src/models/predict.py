"""Prediction strategies: direct and recursive 16-day forecasting."""

import logging
import re
from typing import Sequence

import numpy as np
import pandas as pd

from src.data.preprocess import inverse_log1p_transform

logger = logging.getLogger(__name__)

_LAG_PATTERN = re.compile(r"_lag_(\d+)$")


def _parse_lag_period(col_name: str) -> int | None:
    m = _LAG_PATTERN.search(col_name)
    return int(m.group(1)) if m else None


def predict_direct(
    model,
    X_test: np.ndarray,
) -> np.ndarray:
    return model.predict(X_test)


def predict_recursive(
    model,
    df_history: pd.DataFrame,
    df_future: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "sales_log1p",
    lag_cols: list[str] | None = None,
    horizon: int = 16,
    groupby_cols: Sequence[str] = ("store_nbr", "item_nbr"),
) -> pd.DataFrame:
    if lag_cols is None:
        lag_cols = [c for c in feature_cols if "lag_" in c]

    df = pd.concat([df_history, df_future], ignore_index=True).sort_values(["date"])
    df = df.copy()

    predictions = []
    for group_key, group_df in df.groupby(list(groupby_cols)):
        group_df = group_df.sort_values("date").reset_index(drop=True)
        history_len = len(group_df) - horizon
        if history_len < 0:
            logger.warning(
                "Group %s has fewer rows than horizon %d, skipping", group_key, horizon
            )
            continue
        future_preds = np.zeros(horizon)

        for day in range(horizon):
            idx = history_len + day
            row = group_df.iloc[idx : idx + 1].copy()

            for lag_col in lag_cols:
                lag_period = _parse_lag_period(lag_col)
                if lag_period is None:
                    continue
                if lag_period <= day:
                    lookback = day - lag_period
                    if lookback < len(future_preds):
                        row[lag_col] = future_preds[lookback]

            features = row[feature_cols].values.astype(np.float32)
            pred = model.predict(features)[0]
            future_preds[day] = pred

        forecast_date = group_df.iloc[history_len:]["date"].values
        for i, (date, pred) in enumerate(zip(forecast_date, future_preds)):
            store, item = group_key
            predictions.append(
                {
                    "date": date,
                    "store_nbr": store,
                    "item_nbr": item,
                    "sales_pred_log1p": pred,
                    "sales_pred": inverse_log1p_transform(np.array([pred]))[0],
                }
            )

    result_df = pd.DataFrame(predictions)
    logger.info("Recursive prediction complete: %d rows", len(result_df))
    return result_df


def predict_direct_simple(
    models: dict,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    strategy: str = "global",
) -> pd.DataFrame:
    results = []

    if strategy == "global":
        model = models.get("global")
        if model is None:
            raise ValueError("Global model not found")
        X_test = df_test[feature_cols].values.astype(np.float32)
        preds = model.predict(X_test)
        results.append(
            df_test[["date", "store_nbr", "item_nbr"]].assign(
                sales_pred_log1p=preds,
                sales_pred=inverse_log1p_transform(preds),
            )
        )
    elif strategy == "per_family":
        for family, model in models.items():
            family_df = df_test[df_test["family"] == family]
            if family_df.empty:
                continue
            X_test = family_df[feature_cols].values.astype(np.float32)
            preds = model.predict(X_test)
            results.append(
                family_df[["date", "store_nbr", "item_nbr"]].assign(
                    sales_pred_log1p=preds,
                    sales_pred=inverse_log1p_transform(preds),
                )
            )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return pd.concat(results, ignore_index=True)
