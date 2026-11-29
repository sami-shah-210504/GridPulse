"""Drift detector tests on synthetic data (no data files needed)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring.monitor import (
    EXIT_DRIFT,
    EXIT_ERROR,
    EXIT_NO_DRIFT,
    MONITORED,
    detect_drift,
    main,
    psi,
    simulate_shift,
    split_reference_current,
)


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


# --- command line: default periods, exit codes, report contents -------------------

def make_table(n=3000, seed=0, late_temperature_shift=0.0):
    df = make_df(n, seed)
    df.insert(0, "timestamp", pd.date_range("2023-01-01", periods=n, freq="h"))
    df.loc[df.index >= int(n * 0.85), "temperature_c"] += late_temperature_shift
    df.loc[df.index >= int(n * 0.85), ["demand_lag_1", "demand_roll_mean_24"]] *= (
        1.2 if late_temperature_shift else 1.0)
    return df


def test_default_current_is_the_latest_period():
    ref, cur = split_reference_current(make_table(), 0.70, 0.15)
    assert len(ref) == 2100 and len(cur) == 450
    assert ref["timestamp"].max() < cur["timestamp"].min()
    assert cur["timestamp"].max() == make_table()["timestamp"].max()


@pytest.mark.parametrize("n", [3000, 17376, 21720])  # synthetic, v1-data and v2-data sizes
def test_default_periods_equal_the_train_and_test_splits(n):
    from src.features.preprocessing import time_split
    from src.utils.config import load_config

    split = load_config()["split"]
    table = make_table(n)
    train, _, test = time_split(table, split["train_frac"], split["val_frac"])
    ref, cur = split_reference_current(table, split["train_frac"],
                                       round(1 - split["train_frac"] - split["val_frac"], 10))
    pd.testing.assert_frame_equal(ref, train)
    pd.testing.assert_frame_equal(cur, test)


@pytest.mark.parametrize("ref_frac, cur_frac", [(0.9, 0.2), (0.0, 0.15), (0.7, 1.0)])
def test_bad_fractions_are_rejected(ref_frac, cur_frac):
    with pytest.raises(ValueError):
        split_reference_current(make_table(), ref_frac, cur_frac)


def run_main(tmp_path, table, *extra):
    pytest.importorskip("pyarrow")
    path = tmp_path / "features.parquet"
    table.to_parquet(path, index=False)
    out = tmp_path / "out"
    code = main(["--features-path", str(path), "--out-dir", str(out), "--no-html", *extra])
    report = json.loads((out / "drift_report.json").read_text()) if (out / "drift_report.json").exists() else None
    return code, report


def test_main_exit_0_without_drift(tmp_path):
    code, report = run_main(tmp_path, make_table())
    assert code == EXIT_NO_DRIFT == 0 and report["drift_detected"] is False
    assert report["current_period"]["end"].startswith("2023-05-05")  # last row of the table
    assert report["simulated_shift"] is None and report["decision_rule"] == "psi"


def test_main_exit_99_on_real_shift_in_the_latest_period(tmp_path):
    code, report = run_main(tmp_path, make_table(late_temperature_shift=8.0))
    assert code == EXIT_DRIFT == 99 and report["drift_detected"] is True


def test_main_exit_99_on_simulated_shift(tmp_path):
    code, report = run_main(tmp_path, make_table(), "--shift-temperature", "8", "--demand-factor", "1.2")
    assert code == 99 and report["simulated_shift"] == {"temperature_delta": 8.0, "demand_factor": 1.2}


def test_main_exit_1_on_errors(tmp_path):
    code, report = run_main(tmp_path, make_table().drop(columns=["humidity_pct"]))
    assert code == EXIT_ERROR == 1 and report is None
    code, _ = run_main(tmp_path, make_table(), "--current-fraction", "0.5")  # overlaps the reference
    assert code == 1
    assert main(["--features-path", str(tmp_path / "missing.parquet"), "--no-html"]) == 1


def test_evidently_report_is_written_with_our_rule(tmp_path):
    pytest.importorskip("evidently")
    from src.monitoring.monitor import write_evidently_report

    ref = make_df(seed=0)
    cur = simulate_shift(make_df(seed=1), temperature_delta=8.0, demand_factor=1.2)
    path = tmp_path / "drift.html"
    assert write_evidently_report(ref, cur, MONITORED, path) is True
    html = path.read_text()
    assert len(html) > 10_000 and "PSI" in html
