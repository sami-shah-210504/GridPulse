"""The training pipeline's steps as plain functions over files.

Each Kubeflow component (pipelines/kubeflow/components.py) is a thin wrapper around
one of these, so the steps can be tested and run without Kubeflow. They reproduce
src/models/train.py exactly (same split, parameters, seed, selection rule and quality
gate), but split into stages that pass files to each other:

    split          feature table -> train / val / test parquet files
    train          one model per call (xgboost, lightgbm, random_forest)
    select_and_gate  choose a model, apply the quality gate on validation and test
    package        write the candidate in the same layout the API loads

Nothing here imports Feast, DVC or MLflow, so it runs in a small environment.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import joblib
import pandas as pd

from src.features.preprocessing import TARGET, time_split
from src.models.baseline import score_baseline
from src.models.common import ID_COLS, MODEL_NAMES, make_model, xy
from src.models.evaluate import compute_metrics, passes_gate

RMSE_TOLERANCE = 0.02          # same as src/models/train.py (a test checks this)
BASELINE_LAGS = (168, 24, 1)
SCORES = ("r2", "rmse", "mae", "mape")


def _parent(path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _size_mb(model) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "m.joblib"
        joblib.dump(model, p, compress=3)
        return p.stat().st_size / 1e6


def split(features_path, train_frac: float, val_frac: float,
          train_path, val_path, test_path) -> dict:
    """Chronological split of the feature table, as in training."""
    df = pd.read_parquet(features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    parts = dict(zip(("train", "val", "test"), time_split(df, train_frac, val_frac)))
    for name, path in zip(parts, (train_path, val_path, test_path)):
        parts[name].to_parquet(_parent(path), index=False)
    return {name: {"rows": len(part), "start": str(part["timestamp"].min()),
                   "end": str(part["timestamp"].max())} for name, part in parts.items()}


def tuned_params(params_path, model_name: str) -> dict:
    """Tuned parameters from configs/best_params.json, or {} for the defaults."""
    path = Path(params_path) if params_path else None
    if not path or not path.exists():
        return {}
    return json.loads(path.read_text()).get(model_name, {}).get("params", {})


def train(model_name: str, train_path, val_path, model_path, params: dict | None = None) -> dict:
    """Fit one model; save it; return its validation metrics, size and training time."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown model: {model_name}")
    train_df, val_df = pd.read_parquet(train_path), pd.read_parquet(val_path)
    X_train, y_train = xy(train_df, TARGET)
    X_val, y_val = xy(val_df, TARGET)
    model = make_model(model_name, params or {})
    start = time.time()
    model.fit(X_train, y_train)
    metrics = compute_metrics(y_val, model.predict(X_val))
    metrics["train_secs"] = float(time.time() - start)
    metrics["size_mb"] = _size_mb(model)
    joblib.dump(model, _parent(model_path), compress=3)
    return metrics


def select_and_gate(model_paths: dict, val_path, test_path, min_r2: float,
                    rmse_tolerance: float = RMSE_TOLERANCE) -> dict:
    """train.py's rule: among models within rmse_tolerance of the best validation RMSE,
    take the smallest file; it must reach min_r2 and beat the best seasonal baseline on
    validation, and then again on the test set, which is scored once."""
    val_df, test_df = pd.read_parquet(val_path), pd.read_parquet(test_path)
    X_val, y_val = xy(val_df, TARGET)
    X_test, y_test = xy(test_df, TARGET)

    results = {}
    for name, path in model_paths.items():
        model = joblib.load(path)
        results[name] = compute_metrics(y_val, model.predict(X_val))
        results[name]["size_mb"] = Path(path).stat().st_size / 1e6
    best_rmse = min(r["rmse"] for r in results.values())
    eligible = [n for n in results if results[n]["rmse"] <= best_rmse * (1 + rmse_tolerance)]
    selected = min(eligible, key=lambda n: results[n]["size_mb"])

    val_base = {f"baseline_lag{k}": score_baseline(val_df, f"demand_lag_{k}") for k in BASELINE_LAGS}
    best_val_base = max(b["r2"] for b in val_base.values())
    best = results[selected]
    passed = passes_gate(best, min_r2) and best["r2"] > best_val_base
    reason = None if passed else "validation: below min_r2 or not better than the best baseline"

    test_metrics, best_test_base = None, None
    if passed:
        test_metrics = compute_metrics(y_test, joblib.load(model_paths[selected]).predict(X_test))
        best_test_base = max(score_baseline(test_df, f"demand_lag_{k}")["r2"] for k in BASELINE_LAGS)
        passed = passes_gate(test_metrics, min_r2) and test_metrics["r2"] > best_test_base
        reason = None if passed else "test: below min_r2 or not better than the best baseline"

    return {
        "selected": selected, "within_tolerance": eligible,
        "decision": "PASS" if passed else "FAIL", "reason": reason,
        "min_r2": min_r2, "rmse_tolerance": rmse_tolerance,
        "validation": {**val_base, **results}, "test": test_metrics,
        "best_baseline_r2": {"validation": best_val_base, "test": best_test_base},
        "features": list(X_val.columns),
    }


def package(selected_model_path, result: dict, out_dir) -> Path | None:
    """Write a passing candidate as model.joblib + train_metrics.json (the layout the API
    and the regression tests read). A failing candidate is not written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # clear the previous run's candidate, so a FAIL never leaves an older model behind
    for stale in ("model.joblib", "train_metrics.json", "pipeline_result.json"):
        (out / stale).unlink(missing_ok=True)
    (out / "pipeline_result.json").write_text(json.dumps(result, indent=2))
    if result["decision"] != "PASS":
        return None
    shutil.copy(selected_model_path, out / "model.joblib")
    (out / "train_metrics.json").write_text(json.dumps({
        k: result[k] for k in ("selected", "within_tolerance", "validation", "test", "features")
    }, indent=2))
    return out / "model.joblib"


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS + [TARGET]]
