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
        registry.register(PROCESSES)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST



# --- Resource utilisation (CPU and memory of the API's processes) -----------------
# Under Gunicorn the master and its workers are separate processes; this sums them,
# read from /proc on Linux (no extra library). Elsewhere it reports this process only.

class ProcessTreeCollector:
    """gridpulse_process_cpu_seconds_total, gridpulse_process_resident_memory_bytes and
    gridpulse_processes for the Gunicorn master and its workers (or this process)."""

    def __init__(self, proc: str = "/proc"):
        self.proc = proc
        self.ticks = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        self.page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

    def _stat(self, pid: int):
        """(parent pid, CPU seconds) from /proc/<pid>/stat, or None if it is gone."""
        try:
            with open(f"{self.proc}/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            return None
        return int(fields[1]), (int(fields[11]) + int(fields[12])) / self.ticks

    def _rss(self, pid: int) -> int:
        try:
            with open(f"{self.proc}/{pid}/statm") as f:
                return int(f.read().split()[1]) * self.page
        except (OSError, IndexError, ValueError):
            return 0

    def pids(self, root: int) -> list[int]:
        """root and its direct children (Gunicorn's workers)."""
        found = [root]
        try:
            names = os.listdir(self.proc)
        except OSError:
            return found
        for name in names:
            if name.isdigit() and int(name) != root:
                st = self._stat(int(name))
                if st and st[0] == root:
                    found.append(int(name))
        return found

    def collect(self):
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
        if not os.path.isdir(self.proc):
            return
        root = os.getppid() if MULTIPROCESS else os.getpid()   # Gunicorn master, or this process
        pids = self.pids(root)
        cpu = sum((self._stat(p) or (0, 0.0))[1] for p in pids)
        rss = sum(self._rss(p) for p in pids)
        yield CounterMetricFamily("gridpulse_process_cpu_seconds",
                                  "CPU time used by the API's processes (seconds)", value=cpu)
        yield GaugeMetricFamily("gridpulse_process_resident_memory_bytes",
                                "Resident memory of the API's processes (bytes)", value=rss)
        yield GaugeMetricFamily("gridpulse_processes",
                                "Number of API processes (Gunicorn master and workers)", value=len(pids))


PROCESSES = ProcessTreeCollector()
if not MULTIPROCESS:
    REGISTRY.register(PROCESSES)
