"""Ensemble blending strategies for model predictions."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def simple_average(
    predictions: list[pd.DataFrame], weight_col: str = "sales_pred"
) -> pd.DataFrame:
    base = predictions[0][["date", "store_nbr", "item_nbr"]].copy()
    base["sales_pred"] = np.mean(
        [df[weight_col].to_numpy() for df in predictions], axis=0
    )
    return base


def weighted_average(
    predictions: list[pd.DataFrame],
    weights: list[float],
    weight_col: str = "sales_pred",
) -> pd.DataFrame:
    normalized_weights = np.array(weights) / sum(weights)
    base = predictions[0][["date", "store_nbr", "item_nbr"]].copy()
    base["sales_pred"] = sum(
        w * df[weight_col].to_numpy() for w, df in zip(normalized_weights, predictions)
    )
    return base


def rank_blend(
    predictions: list[pd.DataFrame], weight_col: str = "sales_pred"
) -> pd.DataFrame:
    base = predictions[0][["date", "store_nbr", "item_nbr"]].copy()
    all_ranks = []

    for df in predictions:
        all_ranks.append(df[weight_col].rank(pct=True).to_numpy())

    base["sales_pred"] = np.mean(all_ranks, axis=0) * predictions[0][weight_col].max()
    return base


def blend_global_and_family(
    global_pred: pd.DataFrame,
    family_pred: pd.DataFrame,
    global_weight: float = 0.3,
    family_weight: float = 0.7,
) -> pd.DataFrame:
    merged = global_pred.merge(
        family_pred,
        on=["date", "store_nbr", "item_nbr"],
        suffixes=("_global", "_family"),
    )
    merged["sales_pred"] = (
        global_weight * merged["sales_pred_global"]
        + family_weight * merged["sales_pred_family"]
    )
    return merged[["date", "store_nbr", "item_nbr", "sales_pred"]]
