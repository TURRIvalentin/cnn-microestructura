"""MLflow tracking with a local file store (``./mlruns``, git-ignored)."""

from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import mlflow
import pandas as pd


def setup_tracking(experiment: str, root: Path = Path(".")) -> None:
    """Point MLflow at ``<root>/mlruns`` and select (or create) ``experiment``.

    The project tracks with plain files (agreed convention). MLflow >= 3.x puts the
    file store in maintenance mode and requires an explicit opt-in to use it.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri((root / "mlruns").resolve().as_uri())
    mlflow.set_experiment(experiment)


def git_commit() -> str:
    """Current commit hash, or ``"unknown"`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _metric_key(name: str) -> str:
    """MLflow-safe metric name (``f1[pearlite+spheroidite]`` -> ``f1_pearlite_spheroidite``)."""
    return re.sub(r"[^0-9A-Za-z_\-. /]", "_", name).strip("_")


def log_cv_run(run_name: str, params: dict, fold_metrics: pd.DataFrame) -> None:
    """Log a parent run with mean/std metrics and one nested child run per fold."""
    numeric = fold_metrics.select_dtypes("number").drop(columns=["repeat", "fold"])
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("git_commit", git_commit())
        mlflow.log_params(params)
        for col in numeric.columns:
            mean, std = numeric[col].mean(), numeric[col].std(ddof=1)
            if not math.isnan(mean):
                mlflow.log_metric(f"{_metric_key(col)}_mean", float(mean))
            if not math.isnan(std):
                mlflow.log_metric(f"{_metric_key(col)}_std", float(std))
        for row in fold_metrics.itertuples(index=False):
            record = row._asdict()
            name = f"{run_name}/r{record['repeat']}f{record['fold']}"
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({**params, "repeat": record["repeat"], "fold": record["fold"]})
                mlflow.log_metrics(
                    {
                        _metric_key(k): float(v)
                        for k, v in zip(fold_metrics.columns, row, strict=True)
                        if k in numeric.columns and not math.isnan(float(v))
                    }
                )
