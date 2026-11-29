"""Tests for src/data/validation.py on synthetic data (the report is redirected to a temp dir)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import validation as v


@pytest.fixture(autouse=True)
def report_path(tmp_path, monkeypatch):
    path = tmp_path / "validation_report.json"
    monkeypatch.setattr(v, "REPORT_PATH", path)  # never touch the real, DVC-tracked report
    return path


def make_df(n=240):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=n, freq="h"),
            "demand_mwh": 20000.0 + np.arange(n),
            "temperature_c": 15.0,
            "humidity_pct": 50.0,
            "wind_speed_kmh": 10.0,
            "cloud_cover_pct": 20.0,
            "solar_radiation_wm2": 100.0,
        }
    )


def assert_failed(df, report_path, match):
    with pytest.raises(v.DataValidationError, match=match):
        v.validate(df)
    saved = json.loads(report_path.read_text())
    assert saved["passed"] is False and saved["failures"]


def test_clean_data_passes_and_writes_report(report_path):
    report = v.validate(make_df())
    assert report["passed"] is True and report["failures"] == []
    assert report["rows"] == 240
    assert report["max_gap_hours"] == 1.0
    assert report["time_range"][0].startswith("2023-01-01")
    assert json.loads(report_path.read_text()) == report


def test_missing_column_fails(report_path):
    assert_failed(make_df().drop(columns=["humidity_pct"]), report_path, "schema")


def test_unexpected_column_fails(report_path):
    df = make_df()
    df["extra"] = 1
    assert_failed(df, report_path, "schema")


@pytest.mark.parametrize(
    "column, bad_value",
    [
        ("demand_mwh", -5.0),
        ("temperature_c", 100.0),
        ("humidity_pct", 120.0),
        ("cloud_cover_pct", -1.0),
        ("wind_speed_kmh", 300.0),
        ("solar_radiation_wm2", -10.0),
    ],
)
def test_out_of_range_value_fails(report_path, column, bad_value):
    df = make_df()
    df.loc[10, column] = bad_value
    assert_failed(df, report_path, "schema")


def test_duplicate_timestamps_fail(report_path):
    df = make_df()
    df.loc[5, "timestamp"] = df.loc[4, "timestamp"]
    assert_failed(df, report_path, "schema")


def test_missing_timestamp_fails(report_path):
    df = make_df()
    df.loc[3, "timestamp"] = pd.NaT
    assert_failed(df, report_path, "schema")


def test_missing_ratio_over_limit_fails(report_path):
    df = make_df(240)
    df.loc[:14, "demand_mwh"] = np.nan  # 15 of 240 = 6.25%, over the 5% limit
    assert_failed(df, report_path, "missing")


def test_missing_ratio_at_limit_passes():
    df = make_df(240)
    df.loc[:11, "demand_mwh"] = np.nan  # 12 of 240 = exactly 5%
    report = v.validate(df)
    assert report["missing_ratio"]["demand_mwh"] == 0.05


def test_gap_over_limit_fails(report_path):
    df = make_df().drop(index=range(100, 108))  # 8 hours removed -> a 9-hour hole
    assert_failed(df, report_path, "gap")


def test_gap_at_limit_passes():
    df = make_df().drop(index=range(100, 105))  # 5 hours removed -> a 6-hour hole
    assert v.validate(df)["max_gap_hours"] == 6.0