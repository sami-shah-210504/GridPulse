"""MLflow helpers: connection, run metadata (data version, Git commit) and registry."""
import os
import subprocess
from pathlib import Path

import mlflow
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.utils.config import PROJECT_ROOT

ROOT = Path(PROJECT_ROOT)
EXPERIMENT = "gridpulse-demand-forecast"
MODEL_NAME = "gridpulse-demand-model"
ALIAS = "candidate"


def setup() -> bool:
    """Connect to MLflow. Returns False (tracking off) if no tracking URI is set."""
    load_dotenv(ROOT / ".env")
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return False
    mlflow.set_experiment(EXPERIMENT)
    return True


def _git(*args) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def _dvc_hash(suffix: str) -> str:
    lock = ROOT / "dvc.lock"
    if not lock.exists():
        return "unknown"
    data = yaml.safe_load(lock.read_text()) or {}
    for stage in (data.get("stages") or {}).values():
        for entry in (stage.get("deps") or []) + (stage.get("outs") or []):
            if str(entry.get("path", "")).endswith(suffix):
                return str(entry.get("md5") or "unknown")
    return "unknown"


def run_metadata() -> dict:
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": str(status not in ("", "unknown")),
        "dvc_raw_data_md5": _dvc_hash("energy_raw.csv"),
        "dvc_features_md5": _dvc_hash("energy_features.parquet"),
    }


def log_run(run_name, params, metrics, features=None, artifact=None, tags=None):
    """Log one run. Returns (run_id, artifact source URI or None)."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({**run_metadata(), **(tags or {})})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if features is not None:
            mlflow.log_dict({"features": list(features)}, "features.json")
        source = None
        if artifact is not None:
            mlflow.log_artifact(str(artifact), artifact_path="model_file")
            source = f"{run.info.artifact_uri}/model_file"
        return run.info.run_id, source


def register(run_id: str, source: str) -> str:
    """Register the logged joblib file as a new model version tagged 'candidate'."""
    client = MlflowClient()
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException:
        try:
            client.create_registered_model(MODEL_NAME)
        except MlflowException as e:
            if "already exist" not in str(e).lower():
                raise
    mv = client.create_model_version(MODEL_NAME, source=source, run_id=run_id)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)
    return str(mv.version)