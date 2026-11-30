"""API tests: valid requests, malformed input, error responses, safe logging, and
training-serving consistency. A small model is trained on synthetic data, so no
data files are needed. The last test uses the real model and skips until dvc pull.
"""
import json
import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.features import preprocessing as pp
from src.serving import inputs, model_loader
from src.serving.app import create_app
from src.utils.config import PROJECT_ROOT, load_config

CFG = load_config()


def make_raw(days=30, seed=0):
    n = days * 24
    ts = pd.date_range("2024-03-01", periods=n, freq="h")
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({"timestamp": ts})
    raw[pp.TARGET] = 20000 + 3000 * np.sin(2 * np.pi * (ts.hour - 14) / 24) + rng.normal(0, 100, n)
    raw["temperature_c"] = 15 + 5 * np.sin(2 * np.pi * ts.hour / 24)
    raw["humidity_pct"] = 60.0
    raw["wind_speed_kmh"] = 10.0
    raw["cloud_cover_pct"] = 50.0
    raw["solar_radiation_wm2"] = np.clip(400 * np.sin(2 * np.pi * (ts.hour - 6) / 24), 0, None)
    return raw


RAW = make_raw()
FEATURES_DF = pp.build_features(RAW, CFG)
FEATURE_COLS = pp.get_feature_columns(FEATURES_DF)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    model = Ridge().fit(FEATURES_DF[FEATURE_COLS], FEATURES_DF[pp.TARGET])
    joblib.dump(model, d / "model.joblib")
    (d / "train_metrics.json").write_text(json.dumps({
        "selected": "ridge", "features": FEATURE_COLS, "test": {"r2": 0.99}}))
    return d, model


@pytest.fixture()
def client(artifacts, monkeypatch):
    d, _ = artifacts
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    loaded = model_loader.load(d / "model.joblib", d / "train_metrics.json", d / "absent.json")
    return create_app(model=loaded, config=CFG).test_client()


def row(i=-1):
    return {c: float(FEATURES_DF[c].iloc[i]) for c in FEATURE_COLS}


def raw_row(i, with_demand=True):
    r = RAW.iloc[i]
    out = {"timestamp": r["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ")}
    cols = [pp.TARGET, *pp.WEATHER_COLS] if with_demand else pp.WEATHER_COLS
    out.update({c: float(r[c]) for c in cols})
    return out


def history_body(t):
    """168 hours before raw row t, plus the weather for hour t."""
    return {"history": [raw_row(i) for i in range(t - 168, t)], "next": raw_row(t, with_demand=False)}


# --- health and metadata ---------------------------------------------------------

def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["model_loaded"] is True


def test_health_503_without_model(tmp_path):
    app = create_app(config=CFG, load_model=False)
    r = app.test_client().get("/health")
    assert r.status_code == 503 and r.get_json()["model_loaded"] is False
    assert app.test_client().post("/predict", json={"instances": [row()]}).status_code == 503


def test_missing_model_file_is_reported(tmp_path):
    with pytest.raises(model_loader.ModelNotAvailable):
        model_loader.load(tmp_path / "nope.joblib", tmp_path / "m.json", tmp_path / "x.json")


def test_model_info(client, artifacts):
    info = client.get("/model-info").get_json()
    assert info["algorithm"] == "ridge"
    assert info["features"] == FEATURE_COLS and info["n_features"] == len(FEATURE_COLS)
    assert info["model_version"].startswith("local-") and len(info["sha256"]) == 64


def test_model_version_from_env_and_header(artifacts, monkeypatch):
    d, _ = artifacts
    monkeypatch.setenv("MODEL_VERSION", "4")
    loaded = model_loader.load(d / "model.joblib", d / "train_metrics.json", d / "absent.json")
    r = create_app(model=loaded, config=CFG).test_client().post("/predict", json={"instances": [row()]})
    assert r.get_json()["model_version"] == "4" and r.headers["X-Model-Version"] == "4"


# --- valid predictions -----------------------------------------------------------

def test_predict_single_instance(client, artifacts):
    _, model = artifacts
    r = client.post("/predict", json={"instances": [row()]})
    assert r.status_code == 200
    body = r.get_json()
    expected = model.predict(FEATURES_DF[FEATURE_COLS].iloc[[-1]])[0]
    assert body["n"] == 1 and body["predictions"][0]["demand_mwh"] == pytest.approx(expected, abs=0.06)


def test_predict_batch_keeps_order(client, artifacts):
    _, model = artifacts
    r = client.post("/predict", json={"instances": [row(i) for i in range(10)]})
    got = [p["demand_mwh"] for p in r.get_json()["predictions"]]
    np.testing.assert_allclose(got, model.predict(FEATURES_DF[FEATURE_COLS].iloc[:10]), atol=0.06)


def test_feature_order_in_request_does_not_matter(client):
    a = client.post("/predict", json={"instances": [row()]}).get_json()
    b = client.post("/predict", json={"instances": [dict(reversed(list(row().items())))]}).get_json()
    assert a["predictions"] == b["predictions"]


def test_history_mode_matches_offline_features(client, artifacts):
    """Training-serving skew check: features built by the API from raw history must
    give the same prediction as the offline feature table for the same hour."""
    _, model = artifacts
    t = len(RAW) - 1
    r = client.post("/predict", json=history_body(t))
    assert r.status_code == 200, r.get_json()
    pred = r.get_json()["predictions"][0]
    offline = FEATURES_DF[FEATURES_DF["timestamp"] == RAW["timestamp"].iloc[t]]
    assert pred["timestamp"] == RAW["timestamp"].iloc[t].strftime("%Y-%m-%dT%H:%M:%SZ")
    assert pred["demand_mwh"] == pytest.approx(model.predict(offline[FEATURE_COLS])[0], abs=0.06)


def test_history_built_features_equal_offline_row():
    t = len(RAW) - 50
    X, ts = inputs.parse_history(history_body(t)["history"], history_body(t)["next"], CFG, FEATURE_COLS)
    offline = FEATURES_DF.loc[FEATURES_DF["timestamp"] == ts, FEATURE_COLS].reset_index(drop=True)
    pd.testing.assert_frame_equal(X, offline.astype(float))


def test_history_accepts_utc_offsets(client):
    body = history_body(len(RAW) - 1)
    for item in [*body["history"], body["next"]]:  # same instants written as UTC-8
        ts = pd.Timestamp(item["timestamp"]).tz_convert("America/Los_Angeles")
        item["timestamp"] = ts.isoformat()
    base = client.post("/predict", json=history_body(len(RAW) - 1)).get_json()
    assert client.post("/predict", json=body).get_json()["predictions"] == base["predictions"]


# --- malformed input and error responses -----------------------------------------

@pytest.mark.parametrize("kwargs, status", [
    ({"data": "not json", "content_type": "text/plain"}, 415),
    ({"data": "{bad json", "content_type": "application/json"}, 400),
    ({"json": [1, 2, 3]}, 400),
    ({"json": {}}, 400),
    ({"json": {"instances": []}}, 400),
    ({"json": {"instances": "abc"}}, 400),
    ({"json": {"instances": [{}], "history": []}}, 400),
    ({"json": {"history": []}}, 400),
    ({"json": {"instances": [{}], "extra": 1}}, 400),
])
def test_malformed_requests(client, kwargs, status):
    r = client.post("/predict", **kwargs)
    assert r.status_code == status
    assert "error" in r.get_json()


def test_missing_and_unknown_features_are_named(client):
    bad = row()
    del bad["temperature_c"]
    bad["temp"] = 1.0
    r = client.post("/predict", json={"instances": [bad]})
    assert r.status_code == 422
    details = " ".join(r.get_json()["details"])
    assert "temperature_c" in details and "temp" in details


@pytest.mark.parametrize("value", ["12", None, True, [1], {"v": 1}])
def test_non_numeric_value_rejected(client, value):
    bad = row()
    bad["temperature_c"] = value
    assert client.post("/predict", json={"instances": [bad]}).status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_rejected(client, token):
    # Python's JSON parser accepts these non-standard tokens, so the API must reject them
    bad = row()
    bad["temperature_c"] = 12345.678
    body = json.dumps({"instances": [bad]}).replace("12345.678", token)
    r = client.post("/predict", data=body, content_type="application/json")
    assert r.status_code == 422 and "finite" in r.get_json()["details"][0]


def test_out_of_range_value_rejected(client):
    bad = row()
    bad["humidity_pct"] = 140.0
    r = client.post("/predict", json={"instances": [bad]})
    assert r.status_code == 422 and "humidity_pct" in r.get_json()["details"][0]


def test_too_many_instances(client):
    r = client.post("/predict", json={"instances": [row()] * (inputs.MAX_INSTANCES + 1)})
    assert r.status_code == 413


def test_body_too_large(artifacts, monkeypatch):
    d, _ = artifacts
    monkeypatch.setenv("MAX_BODY_BYTES", "1000")
    loaded = model_loader.load(d / "model.joblib", d / "train_metrics.json", d / "absent.json")
    c = create_app(model=loaded, config=CFG).test_client()
    assert c.post("/predict", json={"instances": [row()] * 20}).status_code == 413


def test_history_too_short(client):
    body = history_body(len(RAW) - 1)
    body["history"] = body["history"][1:]
    assert client.post("/predict", json=body).status_code == 422


def test_history_with_gap(client):
    body = history_body(len(RAW) - 1)
    body["history"] = body["history"][:100] + body["history"][101:] + [raw_row(len(RAW) - 1)]
    body["next"] = raw_row(len(RAW) - 1, with_demand=False)  # keeps 168 rows, but one hour is missing
    r = client.post("/predict", json=body)
    assert r.status_code == 422


def test_next_must_follow_history(client):
    body = history_body(len(RAW) - 2)
    body["next"] = raw_row(len(RAW) - 1, with_demand=False)  # two hours after the last row
    r = client.post("/predict", json=body)
    assert r.status_code == 422 and "next.timestamp" in r.get_json()["details"][0]


def test_history_missing_demand(client):
    body = history_body(len(RAW) - 1)
    body["history"][5]["demand_mwh"] = None
    assert client.post("/predict", json=body).status_code == 422


def test_bad_timestamp(client):
    body = history_body(len(RAW) - 1)
    body["next"]["timestamp"] = "yesterday-ish"
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_route_and_wrong_method_return_json(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.get_json()["error"] == "not_found"
    r = client.get("/predict")
    assert r.status_code == 405 and "error" in r.get_json()


def test_server_error_does_not_leak_details(artifacts):
    class Broken:
        def predict(self, X):
            raise RuntimeError("secret internal detail")

    loaded = model_loader.LoadedModel(Broken(), FEATURE_COLS, {"model_version": "x"})
    r = create_app(model=loaded, config=CFG).test_client().post("/predict", json={"instances": [row()]})
    assert r.status_code == 500 and "secret" not in r.get_data(as_text=True)


# --- logging ---------------------------------------------------------------------

def test_inputs_and_predictions_are_not_logged(client, caplog):
    marker = 13.579246
    bad = row()
    bad["temperature_c"] = marker
    with caplog.at_level(logging.INFO, logger="gridpulse.api"):
        r = client.post("/predict", json={"instances": [bad]}, headers={"X-Request-ID": "abc123"})
    pred = str(r.get_json()["predictions"][0]["demand_mwh"])
    logs = caplog.text
    assert "abc123" in logs and "status=200" in logs and "latency_ms=" in logs
    assert str(marker) not in logs and pred not in logs


# --- consistency with the data validation schema ---------------------------------

def test_ranges_match_validation_schema():
    pytest.importorskip("pandera")
    from src.data.validation import SCHEMA

    for col, (lo, hi) in inputs.RANGES.items():
        stats = {}
        for check in SCHEMA.columns[col].checks:
            stats.update(check.statistics)
        assert stats.get("min_value") == lo, col
        assert stats.get("max_value") == hi, col


# --- the real model (after dvc pull) ---------------------------------------------

REAL_MODEL = PROJECT_ROOT / "models" / "model.joblib"
REAL_FEATURES = PROJECT_ROOT / CFG["data"]["processed_path"]


@pytest.mark.skipif(not (REAL_MODEL.exists() and REAL_FEATURES.exists()),
                    reason="trained model or feature table missing: run dvc pull")
def test_real_model_serves_a_valid_prediction():
    app = create_app(config=CFG)
    c = app.test_client()
    assert c.get("/health").status_code == 200
    feats = pd.read_parquet(REAL_FEATURES)
    cols = c.get("/model-info").get_json()["features"]
    last = {k: float(v) for k, v in feats[cols].iloc[-1].items()}
    r = c.post("/predict", json={"instances": [last]})
    assert r.status_code == 200
    pred = r.get_json()["predictions"][0]["demand_mwh"]
    assert 1 <= pred <= 100_000


# --- access control (API_KEY) ----------------------------------------------------

@pytest.fixture()
def keyed_client(artifacts, monkeypatch):
    d, _ = artifacts
    monkeypatch.setenv("API_KEY", "old-key, new-key")  # two keys: rotation without downtime
    loaded = model_loader.load(d / "model.joblib", d / "train_metrics.json", d / "absent.json")
    return create_app(model=loaded, config=CFG).test_client()


@pytest.mark.parametrize("path, method", [("/predict", "post"), ("/model-info", "get")])
def test_protected_routes_refuse_a_missing_or_wrong_key(keyed_client, path, method):
    call = getattr(keyed_client, method)
    kwargs = {"json": {"instances": [row()]}} if method == "post" else {}
    for headers in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}, {"X-API-Key": "old-key "}):
        r = call(path, headers=headers, **kwargs)
        assert r.status_code == 401 and r.get_json()["error"] == "unauthorized", headers


@pytest.mark.parametrize("key", ["old-key", "new-key"])
def test_any_configured_key_is_accepted(keyed_client, key):
    r = keyed_client.post("/predict", json={"instances": [row()]}, headers={"X-API-Key": key})
    assert r.status_code == 200
    assert keyed_client.get("/model-info", headers={"X-API-Key": key}).status_code == 200


def test_health_stays_open_with_a_key_configured(keyed_client):
    assert keyed_client.get("/health").status_code == 200


def test_api_key_is_never_logged(keyed_client, caplog):
    with caplog.at_level(logging.INFO, logger="gridpulse.api"):
        keyed_client.post("/predict", json={"instances": [row()]}, headers={"X-API-Key": "new-key"})
        keyed_client.post("/predict", json={"instances": [row()]}, headers={"X-API-Key": "guess-123"})
    assert "status=200" in caplog.text and "status=401" in caplog.text
    assert "new-key" not in caplog.text and "guess-123" not in caplog.text


def test_open_mode_warns_at_start_up(artifacts, monkeypatch, caplog):
    d, _ = artifacts
    monkeypatch.delenv("API_KEY", raising=False)
    loaded = model_loader.load(d / "model.joblib", d / "train_metrics.json", d / "absent.json")
    with caplog.at_level(logging.WARNING, logger="gridpulse.api"):
        create_app(model=loaded, config=CFG)
    assert "API_KEY is not set" in caplog.text


def test_responses_name_the_instance_that_served_them(client):
    import socket
    r = client.get("/health")
    assert r.get_json()["instance"] == socket.gethostname()
    assert r.headers["X-Served-By"] == socket.gethostname()


def test_registry_metrics_file_describes_the_registered_run():
    out = model_loader.run_metrics(
        {"model": "xgboost", "seed": "42"}, {"stage": "pipeline"},
        {"test_r2": 0.9753, "test_rmse": 513.9, "val_r2": 0.98}, FEATURE_COLS, "5")
    assert out["selected"] == "xgboost" and out["features"] == FEATURE_COLS
    assert out["test"] == {"r2": 0.9753, "rmse": 513.9} and "version 5" in out["source"]
    assert model_loader.run_metrics({}, {}, {}, ["a"], "1")["test"] is None
