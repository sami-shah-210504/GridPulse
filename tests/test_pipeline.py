"""Integration and regression tests.

Integration: preprocessing -> chronological split -> model -> save/load -> predict, on
synthetic data (no files needed). Regression: the trained model on disk must still
reproduce its recorded test metrics and must not fall below the quality gate
(skipped until `dvc pull` has fetched the model and feature table).
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import preprocessing as pp
from src.models.baseline import score_baseline
from src.models.common import make_model
from src.models.evaluate import compute_metrics
from src.utils.config import PROJECT_ROOT, load_config

CFG = load_config()
SPLIT = CFG["split"]
TARGET = pp.TARGET
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "train_metrics.json"
FEATURES_PATH = PROJECT_ROOT / CFG["data"]["processed_path"]
NON_FEATURES = ("timestamp", "region", TARGET)

needs_artifacts = pytest.mark.skipif(
    not (MODEL_PATH.exists() and METRICS_PATH.exists() and FEATURES_PATH.exists()),
    reason="trained model or feature table missing: run dvc pull",
)


def make_raw(days=90):
    """Hourly demand with a daily cycle plus a little noise, so a real model can learn it."""
    n = days * 24
    ts = pd.date_range("2023-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"timestamp": ts})
    raw[TARGET] = 20000 + 3000 * np.sin(2 * np.pi * (ts.hour - 14) / 24) + rng.normal(0, 100, n)
    for col in pp.WEATHER_COLS:
        raw[col] = 10.0
    return raw


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def test_pipeline_end_to_end_on_synthetic_data(tmp_path):
    features = pp.build_features(make_raw(), CFG)
    train, _, test = pp.time_split(features, SPLIT["train_frac"], SPLIT["val_frac"])
    cols = feature_columns(features)

    model = make_model("lightgbm", {"n_estimators": 60, "num_leaves": 8})
    model.fit(train[cols], train[TARGET])
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")

    pred = loaded.predict(test[cols])
    assert pred.shape == (len(test),) and np.isfinite(pred).all()
    np.testing.assert_allclose(pred, model.predict(test[cols]))  # save/load changes nothing
    metrics = compute_metrics(test[TARGET], pred)
    assert metrics["r2"] > 0.9
    assert metrics["rmse"] < score_baseline(test, "demand_lag_1")["rmse"]  # beats persistence


def test_wrong_feature_set_is_rejected():
    features = pp.build_features(make_raw(), CFG)
    cols = feature_columns(features)
    model = make_model("lightgbm", {"n_estimators": 20}).fit(features[cols], features[TARGET])
    with pytest.raises(Exception):
        model.predict(features[cols[:-1]])  # one feature missing


@needs_artifacts
def test_saved_model_reproduces_its_recorded_test_metrics():
    rec = json.loads(METRICS_PATH.read_text())
    features = pd.read_parquet(FEATURES_PATH).sort_values("timestamp").reset_index(drop=True)
    _, _, test = pp.time_split(features, SPLIT["train_frac"], SPLIT["val_frac"])
    pred = joblib.load(MODEL_PATH).predict(test[rec["features"]])
    metrics = compute_metrics(test[TARGET], pred)
    for key in ("r2", "rmse"):
        assert metrics[key] == pytest.approx(rec["test"][key], rel=1e-6)


@needs_artifacts
def test_model_quality_has_not_regressed():
    rec = json.loads(METRICS_PATH.read_text())
    features = pd.read_parquet(FEATURES_PATH).sort_values("timestamp").reset_index(drop=True)
    _, _, test = pp.time_split(features, SPLIT["train_frac"], SPLIT["val_frac"])
    best_baseline_r2 = max(score_baseline(test, f"demand_lag_{k}")["r2"] for k in (168, 24, 1))
    assert rec["test"]["r2"] >= float(CFG["model"]["min_r2"])
    assert rec["test"]["r2"] > best_baseline_r2


@needs_artifacts
def test_recorded_feature_list_matches_the_feature_table():
    rec = json.loads(METRICS_PATH.read_text())
    table = pd.read_parquet(FEATURES_PATH)
    assert rec["features"] == feature_columns(table)  # same names, same order
