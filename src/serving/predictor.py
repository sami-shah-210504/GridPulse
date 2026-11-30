"""The prediction itself, shared by the Flask API (app.py) and the BentoML service
(bento_service.py): both check the request the same way and return the same answer.

    payload, values = predict(body, model, config)

Raises inputs.RequestError (with the HTTP status to return) for a bad request, and
InvalidOutput if the model does not return one finite number per row.
"""
from __future__ import annotations

import numpy as np

from src.serving import inputs
from src.serving.inputs import RequestError

TOP_LEVEL = {"instances", "history", "next"}


class InvalidOutput(RuntimeError):
    """The model returned something other than one finite number per row."""


def predict(body, model, config: dict) -> tuple[dict, np.ndarray]:
    if not isinstance(body, dict):
        raise RequestError(400, "body must be a JSON object")
    has_instances = "instances" in body
    has_history = "history" in body or "next" in body
    if has_instances == has_history:
        raise RequestError(400, "send either 'instances', or 'history' together with 'next'")
    unknown = sorted(set(body) - TOP_LEVEL)
    if unknown:
        raise RequestError(400, f"unknown top-level fields {unknown}")

    if has_instances:
        X = inputs.parse_instances(body["instances"], model.features)
        timestamps = None
    else:
        if "history" not in body or "next" not in body:
            raise RequestError(400, "'history' and 'next' must be sent together")
        X, ts = inputs.parse_history(body["history"], body["next"], config, model.features)
        timestamps = [ts.strftime("%Y-%m-%dT%H:%M:%SZ")]

    values = np.asarray(model.predict(X), dtype=float)
    if values.shape != (len(X),) or not np.isfinite(values).all():
        raise InvalidOutput("model returned an invalid prediction")

    out = [{"demand_mwh": round(float(v), 1)} for v in values]
    if timestamps:
        for item, ts in zip(out, timestamps):
            item["timestamp"] = ts
    return {"model_version": model.version, "n": len(out), "predictions": out}, values
