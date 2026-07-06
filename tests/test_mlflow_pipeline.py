"""Tests for the MLflow pipeline orchestrator's retry behavior."""

import requests

from src.pipeline import mlflow_pipeline


def test_transient_errors_allowlist_is_network_only():
    # Regression test: only actually-transient network errors should be
    # retried. Retrying on any exception (the old behavior) meant a
    # permanent error (bad config, auth failure) burned 3 attempts and
    # ~15s of backoff before failing anyway.
    assert (
        requests.exceptions.ConnectionError in mlflow_pipeline._TRANSIENT_MLFLOW_ERRORS
    )
    assert requests.exceptions.Timeout in mlflow_pipeline._TRANSIENT_MLFLOW_ERRORS
    assert ValueError not in mlflow_pipeline._TRANSIENT_MLFLOW_ERRORS


def test_start_mlflow_run_does_not_retry_non_transient_errors(monkeypatch):
    calls = {"count": 0}

    def boom(*args, **kwargs):
        calls["count"] += 1
        raise ValueError("bad config, will never succeed on retry")

    monkeypatch.setattr(mlflow_pipeline.mlflow, "start_run", boom)

    try:
        mlflow_pipeline.start_mlflow_run("test-run")
    except ValueError:
        pass

    assert calls["count"] == 1
