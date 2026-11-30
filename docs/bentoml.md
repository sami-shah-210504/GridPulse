# BentoML service

`src/serving/bento_service.py` serves the same model as the Flask API with BentoML.
Both call `src/serving/predictor.py`, so a request gets the same validation, the same
status code and the same prediction from either (a test and the smoke test check this).

| | Flask (`src/serving/app.py`) | BentoML (`src/serving/bento_service.py`) |
| --- | --- | --- |
| Predict | `POST /predict` | `POST /predict` (same body) |
| Model info | `GET /model-info` | `POST /model_info` with `{}` (BentoML APIs are POST) |
| Health | `GET /health` | `GET /readyz`, `GET /livez` (built in) |
| Metrics | `GET /metrics` (ours, Step 14) | `GET /metrics` (BentoML's `bentoml_*` metrics) |
| API key | `X-API-Key` when `API_KEY` is set | the same |
| Server | Gunicorn, 2 workers | BentoML's server (Uvicorn) |
| Image | `docker/Dockerfile.api`, port 8000 | `docker/Dockerfile.bento`, port 3000 (3001 on the host) |

Flask stays the deployed server (AWS, Kubernetes). BentoML is the alternative packaging:
typed API from the method signatures, request schema and docs page generated, built-in
health and metrics, and adaptive batching if the model ever needs it.

## Run it in Docker

```bash
dvc pull models/model.joblib reports/train_metrics.json
docker compose --profile bento up --build -d     # first build reuses the API image's layers
docker compose ps                                # bento: (healthy)
docker/smoke_test_bento.sh                       # also compares with Flask if it is running
```

The page http://localhost:3001 shows the generated API documentation.

## Run it without Docker

BentoML gets its own environment, like the Kubeflow pipeline (docs/pipelines.md),
because its dependencies would otherwise have to agree with Feast's and MLflow's:

```bash
uv venv .venv-bento --python 3.12 --seed
.venv-bento/bin/pip install -r requirements-api.txt -r requirements-bento.txt pytest==8.3.2
.venv-bento/bin/python -m pytest tests/test_bento.py -q          # the service tests run here
.venv-bento/bin/bentoml serve src.serving.bento_service:GridPulse --port 3000
```
