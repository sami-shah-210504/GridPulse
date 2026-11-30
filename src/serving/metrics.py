"""Prometheus metrics for the prediction API (Step 14), served at GET /metrics.

    gridpulse_http_requests_total{endpoint, method, status}   requests (scrapes of /metrics excluded)
    gridpulse_http_request_duration_seconds{endpoint}         latency histogram
    gridpulse_predictions_total                               rows predicted
    gridpulse_predicted_demand_mwh                            histogram of the predicted values
    gridpulse_model_info{version, algorithm}                  1 for the loaded model
    gridpulse_model_loaded                                    1 if a model is loaded, else 0

`endpoint` is the route template (`/predict`), never the raw path, so a scanner
requesting random URLs cannot create unbounded label values; unknown paths are
counted as `unmatched`. No request data and no API keys are recorded.

Under Gunicorn every worker is a separate process with its own counters. Gunicorn's
config (docker/gunicorn.conf.py) sets PROMETHEUS_MULTIPROC_DIR before the workers
start; prometheus_client then keeps each worker's values in small memory-mapped files
there, and /metrics adds them up, so one scrape covers all workers. Without that
variable (Flask dev server, tests) the normal in-process registry is used.
"""
from __future__ import annotations

import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
    multiprocess,
)

# no *_created series: Prometheus does not need them, and the multi-worker output
# (Gunicorn) has none, so the in-process output (tests, dev server) now matches it
disable_created_metrics()

# prometheus_client decides at import time whether to use the shared files
MULTIPROCESS = bool(os.environ.get("PROMETHEUS_MULTIPROC_DIR"))

REQUESTS = Counter("gridpulse_http_requests", "HTTP requests by route, method and status",
                   ["endpoint", "method", "status"])
LATENCY = Histogram("gridpulse_http_request_duration_seconds", "Request latency by route",
                    ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0))
PREDICTIONS = Counter("gridpulse_predictions", "Rows predicted")
# hourly demand in this region is roughly 15,000 to 30,000 MWh
PREDICTED_DEMAND = Histogram("gridpulse_predicted_demand_mwh", "Predicted hourly demand (MWh)",
                             buckets=tuple(float(b) for b in range(10_000, 40_001, 2_500)))
MODEL_INFO = Gauge("gridpulse_model_info", "The loaded model (value 1)", ["version", "algorithm"],
                   multiprocess_mode="livemax")
MODEL_LOADED = Gauge("gridpulse_model_loaded", "1 if a model is loaded, else 0",
                     multiprocess_mode="livemax")


def set_model(version: str | None, algorithm: str | None) -> None:
    MODEL_INFO.clear()
    if version is None:
        MODEL_LOADED.set(0)
        return
    MODEL_INFO.labels(version=str(version), algorithm=str(algorithm or "unknown")).set(1)
    MODEL_LOADED.set(1)


def observe_request(endpoint: str, method: str, status: int, seconds: float) -> None:
    REQUESTS.labels(endpoint=endpoint, method=method, status=str(status)).inc()
    LATENCY.labels(endpoint=endpoint).observe(seconds)


def observe_predictions(values) -> None:
    values = list(values)
    PREDICTIONS.inc(len(values))
    for v in values:
        PREDICTED_DEMAND.observe(float(v))


def render() -> tuple[bytes, str]:
    """The metrics in Prometheus' text format, summed over all Gunicorn workers."""
    if MULTIPROCESS:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
