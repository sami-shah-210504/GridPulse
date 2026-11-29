"""Tests for src/features/preprocessing.py, using small synthetic data (no files needed).

Synthetic demand is 1000 + hour index, so every lag and rolling value has a closed
form: lag k = demand - k, and the mean of the previous w hours = demand - (w + 1) / 2.
"""
import datetime

import numpy as np
import pandas as pd
import pytest

from src.features import preprocessing as pp
from src.utils.config import PROJECT_ROOT, load_config

CFG = load_config()
F = CFG["features"]
LAGS, WINDOWS = F["lags"], F["rolling_windows"]
N_HOURS = 500
START = pd.Timestamp("2023-01-08 00:00:00")  # naive UTC, like the raw CSV
WARMUP = max(max(LAGS), max(WINDOWS))
NON_FEATURES = ("timestamp", "region", pp.TARGET)


def make_raw(n=N_HOURS):
    raw = pd.DataFrame(
        {
            "timestamp": pd.date_range(START, periods=n, freq="h"),
            pp.TARGET: 1000.0 + np.arange(n),
        }
    )
    for col in pp.WEATHER_COLS:
        raw[col] = 10.0
    return raw


@pytest.fixture(scope="module")
def features():
    return pp.build_features(make_raw(), CFG)


# ---------- cleaning ----------

def test_clean_fills_short_gaps_only():
    raw = make_raw()
    raw.loc[20:22, pp.TARGET] = np.nan  # 3 hours: filled
    raw.loc[50:55, pp.TARGET] = np.nan  # 6 hours: exactly the limit, filled
    raw.loc[100:106, pp.TARGET] = np.nan  # 7 hours: over the limit, left empty
    out = pp.clean(raw, max_gap_hours=6)[pp.TARGET]
    expected = 1000.0 + np.arange(len(raw))
    assert out.iloc[20:23].notna().all()
    np.testing.assert_allclose(out.iloc[20:23], expected[20:23])
    assert out.iloc[50:56].notna().all()
    # a long gap must stay completely empty, not have its first hours filled
    assert out.iloc[100:107].isna().all()


def test_clean_builds_complete_hourly_grid_and_drops_duplicates():
    raw = make_raw()
    raw = raw.drop(index=[200, 201])  # two hours missing from the file
    raw = pd.concat([raw, raw.iloc[[10]]])  # one duplicated row
    out = pp.clean(raw, max_gap_hours=6)
    assert out.index.is_unique and out.index.is_monotonic_increasing
    assert len(out) == N_HOURS
    assert (out.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert out[pp.TARGET].notna().all()


# ---------- demand history features (leakage) ----------

@pytest.mark.parametrize("lag", LAGS)
def test_lag_is_demand_shifted_by_lag_hours(features, lag):
    np.testing.assert_allclose(
        features[f"demand_lag_{lag}"], features[pp.TARGET] - lag
    )


@pytest.mark.parametrize("w", WINDOWS)
def test_rolling_window_covers_only_past_hours(features, w):
    # mean of demand[t-w .. t-1] is demand[t] - (w + 1) / 2 when demand rises by 1 per hour.
    # If the window included the current hour this would be (w - 1) / 2 instead.
    np.testing.assert_allclose(
        features[f"demand_roll_mean_{w}"], features[pp.TARGET] - (w + 1) / 2
    )
    # sample std of w consecutive integers is sqrt(w * (w + 1) / 12)
    np.testing.assert_allclose(
        features[f"demand_roll_std_{w}"], np.sqrt(w * (w + 1) / 12), rtol=1e-6
    )


def test_features_at_hour_t_do_not_depend_on_demand_at_hour_t():
    base = pp.build_features(make_raw(), CFG)
    changed = make_raw()
    changed.loc[300, pp.TARGET] += 5000  # raw row 300 is output row 300 - WARMUP
    other = pp.build_features(changed, CFG)
    pos = 300 - WARMUP
    cols = [c for c in base.columns if c not in NON_FEATURES]
    assert base["timestamp"].iloc[pos] == other["timestamp"].iloc[pos]
    pd.testing.assert_series_equal(base.iloc[pos][cols], other.iloc[pos][cols])
    # sanity: the next hour must see the change through its lag, so the check is sensitive
    assert base["demand_lag_1"].iloc[pos + 1] != other["demand_lag_1"].iloc[pos + 1]


# ---------- shape of the feature table ----------

def test_feature_table_is_complete_and_hourly(features):
    assert features.drop(columns="region").notna().all().all()
    assert len(features) == N_HOURS - WARMUP
    assert (features["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert (features["region"] == CFG["data"]["eia_region"]).all()


def test_long_gap_drops_every_row_that_depends_on_it():
    raw = make_raw()
    raw.loc[200:207, pp.TARGET] = np.nan  # 8 hours: too long to fill
    out = pp.build_features(raw, CFG)
    assert out.drop(columns="region").notna().all().all()
    assert len(out) < N_HOURS - WARMUP


# ---------- calendar and weather features ----------

def _local(features):
    ts = pd.to_datetime(features["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert(F["timezone"])


def test_calendar_features_use_local_time(features):
    local = _local(features)
    assert (features["hour"] == local.dt.hour).all()
    assert (features["day_of_week"] == local.dt.dayofweek).all()
    assert (features["month"] == local.dt.month).all()
    assert (features["is_weekend"] == (local.dt.dayofweek >= 5).astype(int)).all()


def test_cyclical_encodings(features):
    np.testing.assert_allclose(features["hour_sin"], np.sin(2 * np.pi * features["hour"] / 24))
    np.testing.assert_allclose(features["hour_cos"], np.cos(2 * np.pi * features["hour"] / 24))
    np.testing.assert_allclose(features["dow_sin"], np.sin(2 * np.pi * features["day_of_week"] / 7))
    np.testing.assert_allclose(features["dow_cos"], np.cos(2 * np.pi * features["day_of_week"] / 7))
    np.testing.assert_allclose(
        features["month_sin"], np.sin(2 * np.pi * (features["month"] - 1) / 12), atol=1e-12
    )
    np.testing.assert_allclose
    np.testing.assert_allclose(
        features["month_cos"], np.cos(2 * np.pi * (features["month"] - 1) / 12), atol=1e-12
    )


def test_holiday_flag_marks_the_local_calendar_day(features):
    local = _local(features)
    mlk_day = datetime.date(2023, 1, 16)  # the only US federal holiday in the synthetic window
    expected = (local.dt.date == mlk_day).astype(int)
    assert expected.sum() > 0
    assert (features["is_holiday"] == expected).all()


def test_degree_features():
    df = pd.DataFrame({"temperature_c": [5.0, 18.0, 30.0]})
    out = pp.add_weather_features(df, base_temp_c=18)
    assert out["heating_degrees"].tolist() == [13.0, 0.0, 0.0]
    assert out["cooling_degrees"].tolist() == [0.0, 0.0, 12.0]


# ---------- chronological split ----------

def test_time_split_sizes_and_order():
    df = pd.DataFrame({"timestamp": pd.date_range("2023-01-01", periods=1000, freq="h")})
    train, val, test = pp.time_split(df, 0.70, 0.15)
    assert (len(train), len(val), len(test)) == (700, 150, 150)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert pd.concat([train, val, test]).equals(df)


def test_split_config_leaves_a_test_set():
    s = CFG["split"]
    assert 0 < s["train_frac"] < 1 and 0 < s["val_frac"] < 1
    assert s["train_frac"] + s["val_frac"] < 1


FEATURES_PATH = PROJECT_ROOT / CFG["data"]["processed_path"]


@pytest.mark.skipif(not FEATURES_PATH.exists(), reason="feature table missing: run dvc pull")
def test_real_split_is_chronological_and_disjoint():
    df = pd.read_parquet(FEATURES_PATH)
    assert df["timestamp"].is_monotonic_increasing
    s = CFG["split"]
    train, val, test = pp.time_split(df, s["train_frac"], s["val_frac"])
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert len(train) + len(val) + len(test) == len(df)
