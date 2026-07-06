"""Config-driven MLflow pipeline orchestrator with error handling."""

import logging
import uuid
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import requests

from src.data.download import download_dataset, is_dummy_data
from src.data.ingest import ingest_data
from src.data.preprocess import preprocess_data
from src.features.feature_pipeline import (
    build_feature_pipeline,
    get_feature_columns,
    save_features,
)
from src.models.train import train_global_model, train_family_models, split_by_date
from src.models.predict import predict_direct_simple
from src.evaluation.rmsle import rmsle_from_log

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# Only retry actually-transient failures reaching a remote tracking server.
# Retrying on ANY exception (the old behavior) meant auth errors, a bad
# tracking URI, or a permissions issue would burn 3 attempts and ~15s of
# backoff before failing anyway, since none of those succeed on retry.
_TRANSIENT_MLFLOW_ERRORS = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    TimeoutError,
)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(_TRANSIENT_MLFLOW_ERRORS),
)
def start_mlflow_run(run_id: str):
    return mlflow.start_run(run_name=run_id)


def load_config(config_path: str = "config/config.yaml") -> dict:
    from src.config import load_config as load_pydantic_config

    cfg = load_pydantic_config(config_path)

    # Create a dict that matches what the original script expected
    config_dict = cfg.model_dump(by_alias=True)

    # Bridge the gap for 'training' key which was previously assumed
    config_dict["training"] = {
        "test_size": cfg.evaluation.holdout_days,
        "early_stopping_days": cfg.evaluation.early_stopping_days,
        "model_type": cfg.model.global_config.type,
        "params": cfg.model.global_config.params.model_dump(),
    }
    return config_dict


def validate_data_integrity(df: pd.DataFrame) -> None:
    assert df["date"].notna().all(), "Null dates found"
    assert df["store_nbr"].notna().all(), "Null store_nbr found"
    assert df["item_nbr"].notna().all(), "Null item_nbr found"
    assert (df["unit_sales"].clip(lower=0) >= 0).all(), "Negative unit_sales after clip"
    logger.info("Data integrity checks passed")


def run_pipeline(
    config_path: str = "config/config.yaml", run_name: str | None = None
) -> dict[str, Any]:
    config = load_config(config_path)
    run_id = run_name or f"run_{uuid.uuid4().hex[:8]}"

    tracking_uri = config.get("mlflow", {}).get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment_name = config.get("mlflow", {}).get(
        "experiment_name", "demand_forecasting"
    )
    mlflow.set_experiment(experiment_name)

    results = {}
    active_run = None

    try:
        active_run = start_mlflow_run(run_id)
        mlflow.log_params({k: str(v) for k, v in config.get("data", {}).items()})
        mlflow.log_params({k: str(v) for k, v in config.get("features", {}).items()})

        # 1. Download
        raw_dir = config.get("data", {}).get("raw_dir", "data/raw")
        logger.info("Step 1/8: Downloading dataset...")
        download_dataset(destination=raw_dir)

        # A silent fallback to synthetic data (e.g. Kaggle auth failing in a
        # scheduled run) must not be mistaken for a real result — tag it
        # loudly on the run itself rather than leaving it as a log line.
        if is_dummy_data(raw_dir):
            logger.warning("Training on SYNTHETIC dummy data, not the real dataset.")
            mlflow.set_tag("data_source", "dummy")
        else:
            mlflow.set_tag("data_source", "kaggle")

        # 2. Ingest + preprocess
        raw_path = Path(raw_dir)
        logger.info("Step 2/8: Ingesting data...")
        df = ingest_data(raw_path, dtypes=config.get("data", {}).get("dtypes"))
        logger.info("Step 3/8: Preprocessing...")
        df = preprocess_data(df)
        validate_data_integrity(df)
        logger.info("Data shape after preprocess: %s", df.shape)

        # 3. Feature engineering
        logger.info("Step 4/8: Feature engineering...")
        feat_cfg = config.get("features", {})

        lags_cfg = feat_cfg.get("lags", [1, 2, 3, 7, 14, 28, 364, 728])
        if isinstance(lags_cfg, dict):
            lags_cfg = [lag for sublist in lags_cfg.values() for lag in sublist]

        df = build_feature_pipeline(
            df,
            lags=lags_cfg,
            rolling_windows=feat_cfg.get("rolling_windows", [7, 14, 28, 60]),
            rolling_aggs=feat_cfg.get("rolling_aggs", ["mean", "std", "min", "max"]),
            # NB: the config field is `cyclical_encoding`, not `cyclical_cols` —
            # the old key here never matched anything and silently fell back
            # to build_feature_pipeline's hardcoded default every run.
            cyclical_cols=feat_cfg.get("cyclical_encoding"),
            oil_windows=feat_cfg.get("oil_windows", [7, 14, 30]),
            date_features=feat_cfg.get("date_features"),
        )

        features_path = feat_cfg.get("output_path", "data/processed/features.parquet")
        save_features(df, features_path)
        mlflow.log_artifact(str(features_path))

        # 4. Feature cols
        feature_cols = get_feature_columns(df)
        mlflow.log_param("num_features", len(feature_cols))
        logger.info("Using %d features", len(feature_cols))

        # 5. Train/test split
        logger.info("Step 5/8: Train/test split...")
        train_cfg = config.get("training", {})
        test_size = train_cfg.get("test_size", 30)
        # early_stopping_days is a *separate*, smaller window used only to
        # pick when to stop boosting during training. Reusing test_size here
        # would double-holdout: once for the final untouched test set, then
        # again inside training, needlessly shrinking what the model learns from.
        early_stopping_days = train_cfg.get("early_stopping_days", 15)
        df_train, df_test = split_by_date(df, test_size)

        target_col = "sales_log1p"
        model_type = train_cfg.get("model_type", "lightgbm")
        params = train_cfg.get("params")

        # 6. Family models
        logger.info("Step 6/8: Training per-family models...")
        families = df_train["family"].unique().tolist()
        family_models = train_family_models(
            df_train,
            feature_cols,
            families,
            target_col=target_col,
            model_type=model_type,
            params=params,
            test_size=early_stopping_days,
        )

        if family_models:
            family_scores = [metrics["rmsle"] for _, metrics in family_models.values()]
            avg_family_rmsle = float(np.mean(family_scores))
            mlflow.log_metric("avg_family_rmsle", avg_family_rmsle)
            logger.info("Average family RMSLE: %.6f", avg_family_rmsle)
            results["avg_family_rmsle"] = avg_family_rmsle

        # 7. Global model
        logger.info("Step 7/8: Training global model...")
        global_model, global_metrics = train_global_model(
            df_train,
            feature_cols,
            target_col=target_col,
            model_type=model_type,
            params=params,
            test_size=early_stopping_days,
        )
        mlflow.log_metric("global_rmsle", global_metrics["rmsle"])
        results["global_rmsle"] = global_metrics["rmsle"]

        # 8. Predictions
        logger.info("Step 8/8: Making predictions...")
        y_test = df_test[target_col].to_numpy()
        direct_preds = predict_direct_simple(
            {"global": global_model}, df_test, feature_cols, strategy="global"
        )
        test_rmsle = rmsle_from_log(y_test, direct_preds["sales_pred_log1p"].to_numpy())
        mlflow.log_metric("test_rmsle", test_rmsle)
        results["test_rmsle"] = test_rmsle
        logger.info("Test RMSLE: %.6f", test_rmsle)

    except Exception:
        logger.exception("Pipeline failed")
        if active_run:
            mlflow.end_run(status="FAILED")
        raise
    else:
        mlflow.end_run(status="FINISHED")

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    results = run_pipeline()
    print("\nPipeline results:")
    for k, v in results.items():
        print(f"  {k}: {v:.6f}")
