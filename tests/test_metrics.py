"""Monitoring tests (Step 14): the /metrics endpoint, what it counts, and the Prometheus,
alert and Grafana files that use it.

The counters live in prometheus_client's global registry, so each test compares values
before and after its own requests instead of expecting absolute numbers.
"""
import json
import logging
import re
import runpy
from pathlib import Path

import joblib
import pytest
import yaml
from prometheus_client import REGISTRY
from sklearn.linear_model import Ridge

from src.features import preprocessing as pp
from src.monitoring import traffic
from src.serving import model_loader
from src.serving.app import create_app
from src.utils.config import PROJECT_ROOT, load_config

ROOT = Path(PROJECT_ROOT)
CFG = load_config()
MON = ROOT / "monitoring"
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
ALERTS = yaml.safe_load((MON / "prometheus" / "alerts.yml").read_text())
PROM = yaml.safe_load((MON / "prometheus" / "prometheus.yml").read_text())
DASHBOARD = json.loads((MON / "grafana" / "dashboards" / "gridpulse-api.json").read_text())


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    from tests.test_api import make_raw
    feats = pp.build_features(make_raw(), CFG)
    cols = pp.get_feature_columns(feats)
    d = tmp_path_factory.mktemp("model")
    joblib.dump(Ridge().fit(feats[cols], feats[pp.TARGET]), d / "model.joblib")
    (d / "train_metrics.json").write_text(json.dumps({"selected": "ridge", "features": cols}))
    model = model_loader.load(d / "model.joblib", d / "train_metrics.json", d / "absent.json")
    return model, feats[cols]


@pytest.fixture()
def client(loaded, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    return create_app(model=loaded[0], config=CFG).test_client()


def rows(loaded, n=1):
    X = loaded[1]
    return [{c: float(X[c].iloc[-1 - i]) for c in X.columns} for i in range(n)]


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def requests(endpoint, method, status):
    return value("gridpulse_http_requests_total", endpoint=endpoint, method=method, status=str(status))


# --- the endpoint and what it counts ---------------------------------------------

def test_metrics_endpoint_serves_prometheus_text(client):
    client.get("/health")
    r = client.get("/metrics")
    assert r.status_code == 200 and r.content_type.startswith("text/plain")
    text = r.get_data(as_text=True)
    for name in ("gridpulse_http_requests_total", "gridpulse_http_request_duration_seconds_bucket",
                 "gridpulse_model_info", "gridpulse_model_loaded"):
        assert name in text, name


def test_requests_are_counted_by_route_template_and_status(client, loaded):
    ok, bad = requests("/predict", "POST", 200), requests("/predict", "POST", 422)
    lost = requests("unmatched", "GET", 404)
    latency = value("gridpulse_http_request_duration_seconds_count", endpoint="/predict")
    assert client.post("/predict", json={"instances": rows(loaded)}).status_code == 200
    assert client.post("/predict", json={"instances": [{"hour": 1}]}).status_code == 422
    assert client.get("/admin/../etc/passwd-12345").status_code == 404
    assert requests("/predict", "POST", 200) == ok + 1
    assert requests("/predict", "POST", 422) == bad + 1
    assert requests("unmatched", "GET", 404) == lost + 1      # raw paths never become labels
    assert value("gridpulse_http_request_duration_seconds_count", endpoint="/predict") == latency + 2
    assert "passwd" not in client.get("/metrics").get_data(as_text=True)


def test_every_predicted_row_is_counted_and_its_value_recorded(client, loaded):
    n0 = value("gridpulse_predictions_total")
    c0 = value("gridpulse_predicted_demand_mwh_count")
    s0 = value("gridpulse_predicted_demand_mwh_sum")
    preds = client.post("/predict", json={"instances": rows(loaded, 3)}).get_json()["predictions"]
    assert value("gridpulse_predictions_total") == n0 + 3
    assert value("gridpulse_predicted_demand_mwh_count") == c0 + 3
    # responses are rounded to 0.1 MWh, the histogram keeps the exact values
    assert value("gridpulse_predicted_demand_mwh_sum") - s0 == pytest.approx(
        sum(p["demand_mwh"] for p in preds), abs=0.2)


def test_rejected_requests_record_no_prediction(client):
    n0 = value("gridpulse_predictions_total")
    client.post("/predict", json={"instances": [{"hour": 1}]})
    assert value("gridpulse_predictions_total") == n0


def test_no_created_timestamps_are_exported(client):
    # the same series with one worker (tests, dev server) as with several (Gunicorn)
    assert "_created" not in client.get("/metrics").get_data(as_text=True)


def test_scrapes_are_not_counted(client):
    client.get("/metrics")
    before = requests("/metrics", "GET", 200)
    client.get("/metrics")
    assert requests("/metrics", "GET", 200) == before == 0


def test_model_gauges_follow_the_loaded_model(loaded):
    create_app(model=None, config=CFG, load_model=False)
    assert value("gridpulse_model_loaded") == 0
    model = loaded[0]
    create_app(model=model, config=CFG)
    assert value("gridpulse_model_loaded") == 1
    assert value("gridpulse_model_info", version=model.version, algorithm="ridge") == 1


def test_metrics_stay_open_when_an_api_key_is_set(loaded, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret-key")
    c = create_app(model=loaded[0], config=CFG).test_client()
    assert c.post("/predict", json={"instances": rows(loaded)}).status_code == 401
    r = c.get("/metrics")
    assert r.status_code == 200 and "secret-key" not in r.get_data(as_text=True)


def test_successful_probes_and_scrapes_are_not_logged(client, loaded, caplog):
    with caplog.at_level(logging.INFO, logger="gridpulse.api"):
        client.get("/health")
        client.get("/metrics")
        client.post("/predict", json={"instances": rows(loaded)})
    assert "path=/predict" in caplog.text
    assert "path=/health" not in caplog.text and "path=/metrics" not in caplog.text


def test_a_failing_health_check_is_still_logged(caplog):
    c = create_app(model=None, config=CFG, load_model=False).test_client()
    with caplog.at_level(logging.INFO, logger="gridpulse.api"):
        assert c.get("/health").status_code == 503
    assert "path=/health status=503" in caplog.text


# --- Gunicorn: one set of numbers for all workers --------------------------------

def test_gunicorn_prepares_a_clean_shared_metrics_directory(tmp_path, monkeypatch):
    ns = runpy.run_path(str(ROOT / "docker" / "gunicorn.conf.py"))
    target = tmp_path / "metrics"
    target.mkdir()
    (target / "counter_123.db").write_bytes(b"stale")
    (target / "keep.txt").write_text("not ours")
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(target))
    ns["on_starting"](None)
    assert sorted(p.name for p in target.iterdir()) == ["keep.txt"]
    assert callable(ns["child_exit"])


def test_reading_the_gunicorn_config_does_not_switch_on_multiprocess_mode(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    runpy.run_path(str(ROOT / "docker" / "gunicorn.conf.py"))
    import os
    assert "PROMETHEUS_MULTIPROC_DIR" not in os.environ


# --- Prometheus, alerts and Grafana ----------------------------------------------

def exported_names(client, loaded):
    client.post("/predict", json={"instances": rows(loaded)})
    client.post("/predict", json={"instances": [{"hour": 1}]})
    text = client.get("/metrics").get_data(as_text=True)
    return {re.split(r"[{ ]", line)[0] for line in text.splitlines() if line and not line.startswith("#")}


def referenced_names(exprs):
    return {n for e in exprs for n in re.findall(r"\bgridpulse_[a-z_]+\b", e)}


def test_alerts_and_dashboard_only_use_metrics_the_api_exports(client, loaded):
    names = exported_names(client, loaded)
    rules = [r for g in ALERTS["groups"] for r in g["rules"]]
    exprs = [r["expr"] for r in rules]
    exprs += [t["expr"] for p in DASHBOARD["panels"] for t in p["targets"]]
    used = referenced_names(exprs)
    assert used and used <= names, used - names
    # and every metric the API exports is shown somewhere
    families = {re.sub(r"_(bucket|sum|count)$", "", n) for n in names
                if n.startswith("gridpulse_") and not n.endswith("_created")}
    shown = {re.sub(r"_(bucket|sum|count)$", "", n) for n in used}
    assert families <= shown, families - shown


def test_alert_rules_are_complete():
    rules = {r["alert"]: r for g in ALERTS["groups"] for r in g["rules"]}
    assert {"GridPulseApiDown", "GridPulseModelNotLoaded", "GridPulseHighErrorRate",
            "GridPulseManyRejectedRequests", "GridPulseSlowPredictions",
            "GridPulsePredictionsOutOfRange"} <= set(rules)
    for name, rule in rules.items():
        assert re.fullmatch(r"\d+[smh]", rule["for"]), name
        assert rule["labels"]["severity"] in ("warning", "critical"), name
        assert rule["annotations"]["summary"], name
    assert 'job="gridpulse-api"' in rules["GridPulseApiDown"]["expr"]


def test_prometheus_scrapes_the_api_and_loads_the_rules():
    job = next(j for j in PROM["scrape_configs"] if j["job_name"] == "gridpulse-api")
    assert job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["api:8000"]
    mounts = dict(v.rsplit(":", 1)[0].split(":", 1)[::-1] for v in COMPOSE["prometheus"]["volumes"]
                  if v.startswith("./"))
    assert mounts["/etc/prometheus/prometheus.yml"] == "./monitoring/prometheus/prometheus.yml"
    assert PROM["rule_files"] == ["/etc/prometheus/alerts.yml"]
    assert mounts["/etc/prometheus/alerts.yml"] == "./monitoring/prometheus/alerts.yml"


def test_monitoring_services_are_optional_pinned_and_local_only():
    for name in ("prometheus", "grafana"):
        svc = COMPOSE[name]
        assert svc["profiles"] == ["monitoring"], name          # plain `compose up` stays API only
        assert ":" in svc["image"] and not svc["image"].endswith(":latest"), name
        assert all(p.startswith("127.0.0.1:") for p in svc["ports"]), name
    assert "profiles" not in COMPOSE["api"]


def test_grafana_is_provisioned_with_prometheus_and_the_dashboard():
    prov = MON / "grafana" / "provisioning"
    ds = yaml.safe_load((prov / "datasources" / "prometheus.yml").read_text())["datasources"][0]
    assert ds["url"] == "http://prometheus:9090" and ds["uid"] == "prometheus"
    provider = yaml.safe_load((prov / "dashboards" / "gridpulse.yml").read_text())["providers"][0]
    mounts = [v for v in COMPOSE["grafana"]["volumes"] if v.startswith("./")]
    assert f"./monitoring/grafana/dashboards:{provider['options']['path']}:ro" in mounts
    assert all(p["datasource"]["uid"] == ds["uid"] for p in DASHBOARD["panels"])
    ids = [p["id"] for p in DASHBOARD["panels"]]
    assert len(ids) == len(set(ids)) and DASHBOARD["uid"] == "gridpulse-api"


def test_kubernetes_pods_are_annotated_for_scraping():
    docs = list(yaml.safe_load_all((ROOT / "k8s" / "api-deployment.yaml").read_text()))
    ann = docs[0]["spec"]["template"]["metadata"]["annotations"]
    assert ann == {"prometheus.io/scrape": "true", "prometheus.io/port": "8000",
                   "prometheus.io/path": "/metrics"}


# --- the demonstration traffic ---------------------------------------------------

def test_traffic_rows_are_valid_and_bad_bodies_are_rejected(client):
    import random
    base = json.loads(traffic.SAMPLE.read_text())["instances"][0]
    rng = random.Random(1)
    good = [traffic.make_row(base, rng, 0.8) for _ in range(5)]
    r = client.post("/predict", json={"instances": good})
    assert r.status_code == 200 and r.get_json()["n"] == 5
    assert good[0]["demand_lag_1"] == pytest.approx(base["demand_lag_1"] * 0.8, rel=0.06)
    for _ in range(6):
        assert client.post("/predict", json=traffic.bad_body(base, rng)).status_code == 422



# --- resource utilisation ------------------------------------------------------------

def test_cpu_and_memory_of_the_api_processes_are_exported(client):
    text = client.get("/metrics").get_data(as_text=True)
    for name in ("gridpulse_process_cpu_seconds_total", "gridpulse_process_resident_memory_bytes",
                 "gridpulse_processes"):
        assert name in text, name
    assert value("gridpulse_process_resident_memory_bytes") > 10_000_000      # tens of MB at least
    assert value("gridpulse_process_cpu_seconds_total") > 0
    assert value("gridpulse_processes") >= 1


def test_the_process_tree_includes_the_workers():
    # under Gunicorn the collector starts at the master and adds its children (the workers)
    import os
    import subprocess
    import sys

    from src.serving import metrics
    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc (Linux)")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        pids = metrics.PROCESSES.pids(os.getpid())
        assert os.getpid() in pids and child.pid in pids
    finally:
        child.kill()
