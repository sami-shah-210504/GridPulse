"""Request validation for POST /predict, and conversion to model features.

Two request shapes are accepted (exactly one per request):

1. "instances": ready-made feature rows, one object per row with exactly the
   model's feature names. Used by batch clients and tests.

       {"instances": [{"temperature_c": 12.3, "hour": 16, ..., "cooling_degrees": 0.0}]}

2. "history" + "next": the last 168 hours of observed demand and weather, and the
   weather for the hour to forecast. The API builds the features with the same
   build_features() used for training, so serving cannot drift from training.

       {"history": [{"timestamp": "2024-12-24T23:00:00Z", "demand_mwh": 24007,
                     "temperature_c": 10.8, "humidity_pct": 90, "wind_speed_kmh": 16.7,
                     "cloud_cover_pct": 100, "solar_radiation_wm2": 29.0}, ... 168 rows],
        "next": {"timestamp": "2024-12-31T23:00:00Z", "temperature_c": 11.4, ...}}

Timestamps are UTC. A timestamp with an offset is converted to UTC; one without
an offset is taken to be UTC already, as in the training data.

Errors are raised as RequestError(status, message, details). Details name the
field and the problem, never the submitted value, so they are safe to log.
"""
from __future__ import annotations

import math

import pandas as pd

from src.features import preprocessing as pp

MAX_INSTANCES = 500
HISTORY_HOURS = 168  # the longest lag and rolling window (one week)
MAX_HISTORY_ROWS = 24 * 31

# Plausible physical ranges. Keep in step with SCHEMA in src/data/validation.py:
# tests/test_api.py checks that they agree whenever pandera is installed.
RANGES = {
    "demand_mwh": (1, 100_000),
    "temperature_c": (-40, 60),
    "humidity_pct": (0, 100),
    "wind_speed_kmh": (0, 250),
    "cloud_cover_pct": (0, 100),
    "solar_radiation_wm2": (0, None),
}
RAW_COLS = [pp.TARGET, *pp.WEATHER_COLS]


class RequestError(Exception):
    def __init__(self, status: int, message: str, details: list[str] | None = None):
        super().__init__(message)
        self.status, self.message, self.details = status, message, details or []


def _number(value, where: str, problems: list[str]):
    # bool is a subclass of int in Python, but true/false is never a valid reading
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"{where}: must be a number")
        return None
    if not math.isfinite(value):
        problems.append(f"{where}: must be finite")
        return None
    return float(value)


def _check_range(col: str, value: float | None, where: str, problems: list[str]) -> None:
    if value is None or col not in RANGES:
        return
    lo, hi = RANGES[col]
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        bound = f">= {lo}" if hi is None else f"between {lo} and {hi}"
        problems.append(f"{where}: out of range (must be {bound})")


def _check_keys(obj, expected: list[str], where: str, problems: list[str]) -> bool:
    if not isinstance(obj, dict):
        problems.append(f"{where}: must be an object")
        return False
    missing = [k for k in expected if k not in obj]
    unknown = sorted(k for k in obj if k not in expected)
    if missing:
        problems.append(f"{where}: missing fields {missing}")
    if unknown:
        problems.append(f"{where}: unknown fields {unknown}")
    return not (missing or unknown)


def _fail_if(problems: list[str]) -> None:
    if problems:
        shown = problems[:20] + ([f"... and {len(problems) - 20} more"] if len(problems) > 20 else [])
        raise RequestError(422, "request failed validation", shown)


def _timestamp(value, where: str, problems: list[str]):
    if not isinstance(value, str):
        problems.append(f"{where}: must be an ISO 8601 string")
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        problems.append(f"{where}: not a valid ISO 8601 timestamp")
        return None
    if ts is pd.NaT:
        problems.append(f"{where}: not a valid ISO 8601 timestamp")
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def parse_instances(rows, features: list[str]) -> pd.DataFrame:
    if not isinstance(rows, list) or not rows:
        raise RequestError(400, "'instances' must be a non-empty list")
    if len(rows) > MAX_INSTANCES:
        raise RequestError(413, f"at most {MAX_INSTANCES} instances per request")
    problems: list[str] = []
    records = []
    for i, row in enumerate(rows):
        where = f"instances[{i}]"
        if not _check_keys(row, features, where, problems):
            continue
        rec = {}
        for col in features:
            value = _number(row[col], f"{where}.{col}", problems)
            _check_range(col, value, f"{where}.{col}", problems)
            rec[col] = value
        records.append(rec)
    _fail_if(problems)
    return pd.DataFrame.from_records(records, columns=features)


def parse_history(history, next_hour, config: dict,
                  features: list[str]) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Validate 168 hours of history plus the next hour, then build its features."""
    if not isinstance(history, list):
        raise RequestError(400, "'history' must be a list of hourly rows")
    if not HISTORY_HOURS <= len(history) <= MAX_HISTORY_ROWS:
        raise RequestError(422, f"'history' must have between {HISTORY_HOURS} and "
                                f"{MAX_HISTORY_ROWS} hourly rows, got {len(history)}")
    problems: list[str] = []
    rows = []
    for i, row in enumerate(history):
        where = f"history[{i}]"
        if not _check_keys(row, ["timestamp", *RAW_COLS], where, problems):
            continue
        rec = {"timestamp": _timestamp(row["timestamp"], f"{where}.timestamp", problems)}
        for col in RAW_COLS:
            rec[col] = _number(row[col], f"{where}.{col}", problems)
            _check_range(col, rec[col], f"{where}.{col}", problems)
        rows.append(rec)
    if _check_keys(next_hour, ["timestamp", *pp.WEATHER_COLS], "next", problems):
        nxt = {"timestamp": _timestamp(next_hour["timestamp"], "next.timestamp", problems)}
        for col in pp.WEATHER_COLS:
            nxt[col] = _number(next_hour[col], f"next.{col}", problems)
            _check_range(col, nxt[col], f"next.{col}", problems)
    _fail_if(problems)

    raw = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    steps = raw["timestamp"].diff().dropna()
    if raw["timestamp"].duplicated().any():
        problems.append("history: duplicate timestamps")
    elif not (steps == pd.Timedelta(hours=1)).all():
        problems.append("history: rows must be consecutive hours with no gaps")
    if nxt["timestamp"] - raw["timestamp"].iloc[-1] != pd.Timedelta(hours=1):
        problems.append("next.timestamp: must be exactly one hour after the last history row")
    _fail_if(problems)

    # Features for hour t never use demand at hour t (the leakage tests prove it), so a
    # placeholder target lets the unchanged build_features() produce row t.
    nxt[pp.TARGET] = raw[pp.TARGET].iloc[-1]
    raw = pd.concat([raw, pd.DataFrame([nxt])], ignore_index=True)[["timestamp", *RAW_COLS]]
    built = pp.build_features(raw, config)
    last = built[built["timestamp"] == nxt["timestamp"]]
    if len(last) != 1:
        raise RequestError(422, "could not build features for 'next' from the history given")
    missing = [f for f in features if f not in last.columns]
    if missing:  # model and feature code out of step: a server problem, not the client's
        raise RuntimeError(f"model expects features that build_features() does not produce: {missing}")
    return last[features].astype(float).reset_index(drop=True), nxt["timestamp"]
