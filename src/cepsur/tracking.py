"""Small helpers around MLflow.

Each script opens a run with run(...) and writes the run ID next to its results,
so every number in the report can be traced back to the run that produced it.
"""
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager

# keep MLflow quiet and offline (no telemetry)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
import mlflow  # noqa: E402

from . import config as C  # noqa: E402


def _git_commit() -> str:
    # stored as a tag; returns "uncommitted" when the folder is not a git repo yet
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=C.ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "uncommitted"


@contextmanager
def run(experiment: str, run_name: str, params: dict | None = None, nested: bool = False):
    mlflow.set_tracking_uri(C.TRACKING_URI)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, nested=nested) as r:
        mlflow.set_tag("git_commit", _git_commit())
        mlflow.set_tag("base_seed", C.BASE_SEED)
        if params:
            # MLflow only accepts simple values, so lists/dicts are saved as text
            mlflow.log_params({k: (str(v) if isinstance(v, (list, dict, tuple)) else v)
                               for k, v in params.items()})
        yield r


def log_metrics(d: dict, prefix: str = "") -> None:
    mlflow.log_metrics({f"{prefix}{k}": float(v) for k, v in d.items()})
