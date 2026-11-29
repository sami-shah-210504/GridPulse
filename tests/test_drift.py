"""Drift detector tests on synthetic data (no data files needed)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring.monitor import MONITORED, detect_drift, psi, simulate_shift


def make_df(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "temperature_c": rng.normal(15, 6, n), "humidity_pct": rng.uniform(20, 100, n),
        "wind_speed_kmh": rng.gamma(2, 6, n), "cloud_cover_pct": rng.integers(0, 101, n),
        "solar_radiation_wm2": rng.gamma(1.5, 120, n), "demand_lag_1": rng.normal(25000, 3000, n),
        "demand_roll_mean_24": rng.normal(25000, 2500, n),
    })


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(1).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_large_for_shifted_data():
    rng = np.random.default_rng(2)
    assert psi(rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)) > 0.2


def test_no_drift_on_same_distribution():
    res = detect_drift(make_df(seed=0), make_df(seed=1))
    assert res["drift_detected"] is False and res["drifted_features"] == []


def test_drift_detected_on_shifted_inputs():
    ref = make_df(seed=0)
    cur = simulate_shift(make_df(seed=1), temperature_delta=8.0, demand_factor=1.2)
    res = detect_drift(ref, cur)
    assert res["drift_detected"] is True
    assert "temperature_c" in res["drifted_features"] and "demand_lag_1" in res["drifted_features"]


def test_single_feature_shift_is_below_dataset_threshold():
    res = detect_drift(make_df(seed=0), simulate_shift(make_df(seed=1), temperature_delta=8.0))
    assert res["features"]["temperature_c"]["drifted"] and not res["drift_detected"]


def test_missing_column_raises():
    with pytest.raises(ValueError):
        detect_drift(make_df(), make_df().drop(columns=["humidity_pct"]))


def test_too_few_current_rows_raises():
    with pytest.raises(ValueError):
        detect_drift(make_df(), make_df(n=20))


def test_constant_feature_does_not_crash():
    ref, cur = make_df(), make_df(seed=3)
    ref["cloud_cover_pct"] = 100
    cur["cloud_cover_pct"] = 100
    assert "cloud_cover_pct" in detect_drift(ref, cur)["features"]


def test_monitored_features_exist_in_real_feature_table():
    path = Path("data/processed/energy_features.parquet")
    if not path.exists():
        pytest.skip("needs data/processed/energy_features.parquet (run dvc pull)")
    assert set(MONITORED) <= set(pd.read_parquet(path).columns)
