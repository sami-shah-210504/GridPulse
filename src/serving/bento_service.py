"""BentoML service for the demand model: the same model, input checks and answers as
the Flask API (src/serving/app.py), served by BentoML.

    bentoml serve src.serving.bento_service:GridPulse --port 3000      (in .venv-bento)
    docker compose --profile bento up --build -d                       (http://localhost:3001)

    POST /predict      {"instances": [...]} or {"history": [...], "next": {...}}, as in Flask
    POST /model_info   {} -> model version, algorithm, features, test metrics
    GET  /readyz       200 once the model is loaded (BentoML's own health endpoints:
                       /livez, /readyz; Prometheus metrics at /metrics)

Both servers call src/serving/predictor.py, so a request gets the same validation, the
same status code and the same prediction from either. When API_KEY is set, /predict and
/model_info need the X-API-Key header, as in Flask.

No `from __future__ import annotations` here: BentoML reads the type hints of the API
methods at import time to build the request schema.
"""
import hmac
import os
from http import HTTPStatus
from typing import Any

import bentoml
from bentoml.exceptions import BentoMLException

from src.serving import inputs, model_loader, predictor
from src.utils.config import load_config


class RequestRejected(BentoMLException):
    """A refused request; BentoML answers with error_code as the HTTP status."""

    def __init__(self, status: int, message: str, details: list[str] | None = None):
        text = f"{message}: {'; '.join(details)}" if details else message
        super().__init__(text)
        self.error_code = HTTPStatus(status)
        self.details = details or []


@bentoml.service(name="gridpulse", traffic={"timeout": 30})
class GridPulse:
    def __init__(self) -> None:
        # a missing model stops the service from becoming ready (/readyz), as in Flask
        self.model = model_loader.load()
        self.config = load_config()
        self.api_keys = [k.strip() for k in os.environ.get("API_KEY", "").split(",") if k.strip()]

    def _check_key(self, ctx) -> None:
        if not self.api_keys:
            return
        given = ctx.request.headers.get("x-api-key", "")
        if not any(hmac.compare_digest(given.encode(), k.encode()) for k in self.api_keys):
            raise RequestRejected(401, "missing or invalid X-API-Key header")

    @bentoml.api
    def predict(self, ctx: bentoml.Context,
                instances: list[dict[str, Any]] | None = None,
                history: list[dict[str, Any]] | None = None,
                next: dict[str, Any] | None = None) -> dict[str, Any]:
        self._check_key(ctx)
        body = {k: v for k, v in (("instances", instances), ("history", history), ("next", next))
                if v is not None}
        try:
            payload, _ = predictor.predict(body, self.model, self.config)
        except inputs.RequestError as exc:
            raise RequestRejected(exc.status, exc.message, exc.details) from None
        except predictor.InvalidOutput:
            raise RequestRejected(500, "model returned an invalid prediction") from None
        return payload

    @bentoml.api
    def model_info(self, ctx: bentoml.Context) -> dict[str, Any]:
        self._check_key(ctx)
        return self.model.info
