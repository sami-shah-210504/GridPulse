"""Load the approved model for serving, and fetch it from the MLflow registry.

Serving never trains. It loads one joblib file plus the metadata that says which
version it is and which feature columns it expects, in that order:

    models/model.joblib        the model (DVC output of the `train` stage)
    reports/train_metrics.json feature list and test metrics (written by train.py)
    models/model_meta.json     registry name, version, alias and run id (written
                               by `download`, below; absent for a local DVC model)

Paths can be overridden with MODEL_PATH, METRICS_PATH and MODEL_META_PATH, so a
container can mount them anywhere. MODEL_VERSION overrides the reported version
(for example the image tag set by the deploy workflow).

Fetching a known approved version from the registry:

    python -m src.serving.model_loader --alias candidate      # or --version 4
    python -m src.serving.model_loader --alias production --metrics reports/train_metrics.json

This needs MLFLOW_TRACKING_URI (and the DagsHub username/token) in the environment.
It downloads the joblib file and features.json from the registered run and writes
models/model_meta.json, so /model-info reports the registry version. With --metrics
it also writes the train_metrics.json the API reads (features, algorithm and the test
metrics logged with that run), so an image built around a registry model never carries
another model's metrics; the deploy workflow uses this for `model_alias: production`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.utils.config import PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)

ROOT = Path(PROJECT_ROOT)
DEFAULT_MODEL_PATH = ROOT / "models" / "model.joblib"
DEFAULT_METRICS_PATH = ROOT / "reports" / "train_metrics.json"
DEFAULT_META_PATH = ROOT / "models" / "model_meta.json"
REGISTERED_NAME = "gridpulse-demand-model"  # same as src.models.tracking.MODEL_NAME


class ModelNotAvailable(RuntimeError):
    """The model file or its feature list could not be loaded."""


@dataclass
class LoadedModel:
    model: object
    features: list[str]
    info: dict = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.info.get("model_version", "unknown"))

    def predict(self, X):
        return self.model.predict(X[self.features])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def load(model_path: Path | str | None = None,
         metrics_path: Path | str | None = None,
         meta_path: Path | str | None = None) -> LoadedModel:
    """Load the model and its metadata. Raises ModelNotAvailable if unusable."""
    model_path = Path(model_path or os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH)
    metrics_path = Path(metrics_path or os.environ.get("METRICS_PATH") or DEFAULT_METRICS_PATH)
    meta_path = Path(meta_path or os.environ.get("MODEL_META_PATH") or DEFAULT_META_PATH)

    if not model_path.exists():
        raise ModelNotAvailable(f"model file not found: {model_path} (run dvc pull)")
    try:
        model = joblib.load(model_path)
    except Exception as exc:  # corrupt file, missing library for the model type, ...
        raise ModelNotAvailable(f"could not load {model_path}: {exc}") from exc

    metrics = _read_json(metrics_path)
    meta = _read_json(meta_path)
    features = metrics.get("features") or meta.get("features")
    if not features and hasattr(model, "feature_names_in_"):
        features = [str(c) for c in model.feature_names_in_]
    if not features:
        raise ModelNotAvailable("feature list not found in train_metrics.json, "
                                "model_meta.json or the model itself")

    sha = _sha256(model_path)
    version = (os.environ.get("MODEL_VERSION") or meta.get("version")
               or f"local-{sha[:12]}")
    info = {
        "model_name": meta.get("registered_name", REGISTERED_NAME),
        "model_version": str(version),
        "registry_alias": meta.get("alias"),
        "mlflow_run_id": meta.get("run_id"),
        "algorithm": metrics.get("selected") or type(model).__name__,
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "sha256": sha,
        "n_features": len(features),
        "features": list(features),
        "test_metrics": metrics.get("test"),
        "git_commit": os.environ.get("GIT_COMMIT"),
        "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    logger.info("Loaded model %s (%s, %d features, sha256 %s)",
                info["model_version"], info["algorithm"], len(features), sha[:12])
    return LoadedModel(model=model, features=list(features), info=info)


def download(alias: str | None = "candidate", version: str | None = None,
             dest_dir: Path | str = ROOT / "models",
             metrics_path: Path | str | None = None) -> Path:
    """Fetch an approved model version from the MLflow registry into dest_dir.

    train.py registers the folder `model_file/` of the selected run (it holds
    model.joblib), and logs `features.json` to the same run.
    """
    import mlflow  # imported here so the API image does not need MLflow
    from mlflow import MlflowClient

    from src.models import tracking

    if not tracking.setup():
        raise RuntimeError("MLFLOW_TRACKING_URI is not set")
    client = MlflowClient()
    mv = (client.get_model_version(REGISTERED_NAME, version) if version
          else client.get_model_version_by_alias(REGISTERED_NAME, alias))
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=mv.source, dst_path=tmp))
        src = local / "model.joblib" if local.is_dir() else local
        shutil.copy(src, dest_dir / "model.joblib")
        feats = mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path="features.json", dst_path=tmp)
        features = json.loads(Path(feats).read_text())["features"]
    meta = {"registered_name": REGISTERED_NAME, "version": str(mv.version),
            "alias": alias if not version else None, "run_id": mv.run_id,
            "source": mv.source, "features": features}
    (dest_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    if metrics_path:
        run = client.get_run(mv.run_id).data
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_path).write_text(json.dumps(
            run_metrics(run.params, run.tags, run.metrics, features, mv.version), indent=2))
    logger.info("Downloaded %s version %s to %s", REGISTERED_NAME, mv.version, dest_dir)
    return dest_dir / "model.joblib"


def run_metrics(params: dict, tags: dict, metrics: dict, features: list, version) -> dict:
    """train_metrics.json for a registered model, from what its MLflow run logged."""
    test = {k: metrics[f"test_{k}"] for k in ("r2", "rmse", "mae", "mape") if f"test_{k}" in metrics}
    return {"selected": params.get("model") or tags.get("model") or "unknown",
            "features": list(features), "test": test or None,
            "source": f"{REGISTERED_NAME} version {version} (MLflow registry)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch an approved model from the MLflow registry")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--alias", default="candidate")
    group.add_argument("--version")
    ap.add_argument("--dest", default=str(ROOT / "models"))
    ap.add_argument("--metrics", help="also write train_metrics.json for this model here")
    args = ap.parse_args(argv)
    download(alias=None if args.version else args.alias, version=args.version, dest_dir=args.dest,
             metrics_path=args.metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
