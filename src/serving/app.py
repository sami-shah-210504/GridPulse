"""Flask REST API for hourly demand forecasts.

    GET  /health      200 when a model is loaded, 503 otherwise (readiness probe)
    GET  /model-info  model version, algorithm, file hash, features, test metrics
    POST /predict     forecasts; see src/serving/inputs.py for the two request shapes
    GET  /metrics     Prometheus metrics (src/serving/metrics.py)

Development:  python -m src.serving.app            (Flask dev server, port 8000)
Production:   gunicorn -w 2 -b 0.0.0.0:8000 "src.serving.app:create_app()"

Logging: one line per request with method, path, status, latency, number of rows
and model version. Request bodies and prediction values are never logged. Successful
/health and /metrics calls are not logged: load balancers, Kubernetes probes and
Prometheus call them every few seconds, which would bury the real requests. They are
still counted in the metrics, and a failing /health is logged.

Access control: when the API_KEY environment variable is set (the AWS deployment
injects it from SSM Parameter Store), /predict and /model-info require the header
`X-API-Key: <key>`; /health stays open so health checks work. Several keys can be
given comma-separated, which allows rotating a key without downtime. Without
API_KEY (local development, CI) the API is open and logs a warning at start-up.
/metrics also stays open, like /health: Prometheus scrapes it without a key, and it
holds only counts, latencies, the predicted-value distribution and the model version.
"""
from __future__ import annotations

import hmac
import os
import socket
import time
import uuid

import numpy as np
from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException

from src.serving import inputs, metrics, model_loader
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("gridpulse.api")
MAX_BODY_BYTES = 1_000_000
QUIET_PATHS = ("/health", "/metrics")   # not logged when they succeed
# the container's hostname: the pod name in Kubernetes, the task's in ECS. Reported in
# /health and the X-Served-By header so load balancing across replicas can be seen.
INSTANCE = socket.gethostname()


def _error(status: int, code: str, message: str, details=None):
    body = {"error": code, "message": message}
    if details:
        body["details"] = details
    return jsonify(body), status


def create_app(model: model_loader.LoadedModel | None = None, config: dict | None = None,
               load_model: bool = True) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_BODY_BYTES", MAX_BODY_BYTES))
    app.json.sort_keys = False
    state = {"model": model, "load_error": None}
    cfg = config or load_config()

    if state["model"] is None and load_model:
        try:
            state["model"] = model_loader.load()
        except model_loader.ModelNotAvailable as exc:
            # keep the process up so the error is visible; /health reports 503
            state["load_error"] = str(exc)
            logger.error("Model not loaded: %s", exc)

    app.extensions["gridpulse"] = state
    m = state["model"]
    metrics.set_model(m.version if m else None, m.info.get("algorithm") if m else None)
    api_keys = [k.strip() for k in os.environ.get("API_KEY", "").split(",") if k.strip()]
    if not api_keys:
        logger.warning("API_KEY is not set: /predict and /model-info are open (development mode)")

    def authorised() -> bool:
        if not api_keys:
            return True
        given = request.headers.get("X-API-Key", "")
        # compare against every key in constant time, so timing reveals nothing
        return any(hmac.compare_digest(given.encode(), k.encode()) for k in api_keys)

    @app.before_request
    def _start():
        g.start = time.perf_counter()
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        g.n_rows = 0
        if request.path in ("/predict", "/model-info") and not authorised():
            return _error(401, "unauthorized", "missing or invalid X-API-Key header")

    @app.after_request
    def _log(response):
        seconds = time.perf_counter() - g.start
        latency_ms = seconds * 1000
        m = state["model"]
        response.headers["X-Request-ID"] = g.request_id
        response.headers["X-Served-By"] = INSTANCE
        if m is not None:
            response.headers["X-Model-Version"] = m.version
        if request.path != "/metrics":
            # the route template, so random URLs cannot create new label values
            endpoint = request.url_rule.rule if request.url_rule is not None else "unmatched"
            metrics.observe_request(endpoint, request.method, response.status_code, seconds)
        if request.path in QUIET_PATHS and response.status_code < 400:
            return response
        logger.info("request_id=%s method=%s path=%s status=%d latency_ms=%.1f rows=%d model=%s",
                    g.request_id, request.method, request.path, response.status_code,
                    latency_ms, g.n_rows, m.version if m else "none")
        return response

    @app.errorhandler(HTTPException)
    def _http_error(exc: HTTPException):
        code = (exc.name or "error").lower().replace(" ", "_")
        return _error(exc.code or 500, code, exc.description or exc.name)

    @app.errorhandler(Exception)
    def _unexpected(exc: Exception):
        logger.exception("Unhandled error (request_id=%s)", getattr(g, "request_id", "-"))
        return _error(500, "internal_error", "unexpected server error")

    @app.get("/health")
    def health():
        m = state["model"]
        if m is None:
            return jsonify({"status": "unavailable", "model_loaded": False,
                            "reason": state["load_error"] or "no model", "instance": INSTANCE}), 503
        return jsonify({"status": "ok", "model_loaded": True, "model_version": m.version,
                        "instance": INSTANCE})

    @app.get("/metrics")
    def prometheus_metrics():
        body, content_type = metrics.render()
        return Response(body, content_type=content_type)

    @app.get("/model-info")
    def model_info():
        m = state["model"]
        if m is None:
            return _error(503, "model_unavailable", "no model is loaded")
        return jsonify(m.info)

    @app.post("/predict")
    def predict():
        m = state["model"]
        if m is None:
            return _error(503, "model_unavailable", "no model is loaded")
        if not request.is_json:
            return _error(415, "unsupported_media_type", "send JSON with Content-Type: application/json")
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return _error(400, "bad_request", "body must be a JSON object")

        has_instances = "instances" in body
        has_history = "history" in body or "next" in body
        if has_instances == has_history:
            return _error(400, "bad_request",
                          "send either 'instances', or 'history' together with 'next'")
        unknown = sorted(set(body) - {"instances", "history", "next"})
        if unknown:
            return _error(400, "bad_request", f"unknown top-level fields {unknown}")

        try:
            if has_instances:
                X = inputs.parse_instances(body["instances"], m.features)
                timestamps = None
            else:
                if "history" not in body or "next" not in body:
                    return _error(400, "bad_request", "'history' and 'next' must be sent together")
                X, ts = inputs.parse_history(body["history"], body["next"], cfg, m.features)
                timestamps = [ts.strftime("%Y-%m-%dT%H:%M:%SZ")]
        except inputs.RequestError as exc:
            code = {400: "bad_request", 413: "too_many_rows"}.get(exc.status, "invalid_input")
            return _error(exc.status, code, exc.message, exc.details)

        g.n_rows = len(X)
        preds = np.asarray(m.predict(X), dtype=float)
        if preds.shape != (len(X),) or not np.isfinite(preds).all():
            logger.error("Model returned invalid output (request_id=%s)", g.request_id)
            return _error(500, "internal_error", "model returned an invalid prediction")

        metrics.observe_predictions(preds)
        out = [{"demand_mwh": round(float(p), 1)} for p in preds]
        if timestamps:
            for item, ts in zip(out, timestamps):
                item["timestamp"] = ts
        return jsonify({"model_version": m.version, "n": len(out), "predictions": out})

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
