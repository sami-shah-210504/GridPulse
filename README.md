# GridPulse: Smart Energy Demand Forecasting and Optimization

An end-to-end MLOps system that predicts hourly electricity demand, with automated data validation, training, deployment and monitoring.

**Data:** hourly demand from the [U.S. EIA Open Data API](https://www.eia.gov/opendata/) (California ISO) plus hourly weather from [Open-Meteo](https://open-meteo.com/).
**Models:** XGBoost, LightGBM, Random Forest, with a seasonal baseline for comparison.
**Why it matters:** time-based validation, changing seasonal patterns, and measurable prediction error make it a realistic forecasting problem.

**Data sources and licences.**
- Electricity demand: Source: U.S. Energy Information Administration (EIA), Open Data API, hourly demand for the California ISO balancing authority. U.S. Government data, in the public domain.
- Weather: weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: hourly values for one location (37.77, -122.42) were aligned to UTC, short gaps of up to 6 hours were filled by interpolation, and the values were used to build model features. The free Open-Meteo API is used for non-commercial, academic purposes only.

## Team

| Student | Name | Primary role |
|---|---|---|
| 1 | Sami Shah | Data and ML engineering |
| 2 | _TBD_ | MLOps and automation |
| 3 | _TBD_ | Deployment and reliability |

## Setup

Requires **Python 3.12**. Some pinned packages have no Python 3.13 builds.

```bash
git clone https://github.com/sami-shah-210504/GridPulse.git
cd GridPulse

# Create the environment (uv downloads Python 3.12 if you don't have it)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 --seed .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env               # then add your EIA API key
```

If you already have Python 3.11 or 3.12, `python3 -m venv .venv` works instead of `uv`.

### Environment variables

| Name | Purpose |
|---|---|
| `EIA_API_KEY` | Free key from https://www.eia.gov/opendata/ (required) |
| `MLFLOW_TRACKING_URI` | MLflow server address (used from the experiment-tracking step) |
| `AWS_REGION` | AWS region (used from the deployment step) |

Never commit `.env`. It is in `.gitignore`.

## Usage

Run all commands from the repo root with the virtual environment active.

```bash
python -m src.data.ingestion     # download raw demand + weather -> data/raw/energy_raw.csv
python -m src.data.validation    # validate the raw data, writes reports/validation_report.json
python -m src.features.preprocessing  # features -> data/processed/energy_features.parquet
(cd feature_store/feature_repo && feast apply)   # register features
python -m feature_store.materialize   # offline -> online store
python -m feature_store.retrieve      # retrieval demo
python -m feature_store.generate_docs  # docs/feature_documentation.md
python -m src.models.tune              # tuning -> configs/best_params.json
python -m src.models.train             # select, gate, save, register (needs .env for MLflow)
```

Both commands read their settings from `configs/pipeline_config.yaml` (region, date range, weather location, file paths). Validation exits with an error if the data fails a mandatory check, so a bad dataset never reaches training.

### Data validation checks

- Schema: expected columns, types, unique timestamps, no unexpected columns
- Plausible ranges (for example humidity 0 to 100, demand above 0)
- Missing values: at most 5% null per column
- Time continuity: no gap longer than 6 hours in the hourly series

## Project structure

```
configs/             Pipeline and model settings (YAML)
data/raw/            Raw datasets (tracked by DVC, not Git)
data/processed/      Feature-engineered data (tracked by DVC, not Git)
src/data/            Ingestion and validation
src/features/        Preprocessing and feature engineering
src/models/          Training, tuning, evaluation
src/serving/         API code
src/monitoring/      Drift and performance monitoring
src/utils/           Config loading and logging
tests/               Automated tests
pipelines/           Airflow DAGs and Kubeflow pipelines
feature_store/       Feast feature repository
docker/, k8s/        Container and Kubernetes definitions
.github/workflows/   CI/CD
```

Some folders are still empty. They get filled as each part of the project is built.

## Team workflow

- Nobody commits directly to `main`. It is protected and requires a pull request.
- Create a branch for each piece of work: `git checkout -b feature/<name>`.
- Use clear commit prefixes: `feat:`, `fix:`, `chore:`, `docs:`, `test:`.
- Every PR is reviewed by another team member before merging.

## Project status

- [x] Project setup and repository structure
- [x] Data ingestion and validation
- [x] DVC data versioning and DagsHub
- [x] Preprocessing and feature engineering
- [x] Feast feature store
- [x] Training, tuning and MLflow tracking
- [X] Automated tests
- [x] Flask API and BentoML serving (docs/bentoml.md)
- [x] Docker and Docker Compose
- [X] GitHub Actions CI/CD
- [x] Airflow and Kubeflow pipelines (docs/pipelines.md)
- [x] Kubernetes deployment (local kind cluster: docs/kubernetes.md)
- [x] AWS deployment (setup: docs/aws_deployment.md)
- [x] Monitoring (Prometheus, Grafana, Evidently: docs/monitoring.md)
- [x] Automated retraining, promotion and rollback (docs/retraining.md)
## Data versioning (DVC + DagsHub)
```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <your-dagshub-username>
dvc remote modify origin --local password <your-dagshub-token>
dvc pull        # download the dataset matching this commit
dvc repro       # re-run the pipeline stages
```
See `docs/dvc_workflow.md` for versioning and merge-conflict handling.

## Prediction API (Flask)

The API loads `models/model.joblib` (from `dvc pull`) and its feature list from `reports/train_metrics.json`.

```bash
python -m src.serving.app                                   # dev server on 127.0.0.1:8000
gunicorn -w 2 -b 0.0.0.0:8000 "src.serving.app:create_app()" # production server
python -m src.serving.model_loader --alias candidate          # optional: fetch an approved version from the MLflow registry
```

| Endpoint | Returns |
|---|---|
| `GET /health` | 200 with the model version, or 503 if no model is loaded (use as the readiness probe) |
| `GET /model-info` | Model version, algorithm, file SHA-256, feature list, test metrics |
| `POST /predict` | Forecasts in MWh |
| `GET /` | A browser page: edit the hour, weather and recent demand, press **Forecast demand** |

`/predict` accepts either ready-made feature rows (`{"instances": [{...28 features...}]}`, up to 500) or the last 168 hours of demand and weather plus the weather for the next hour (`{"history": [...], "next": {...}}`). With `history`, the API builds the features with the same `build_features()` used in training. Timestamps are UTC.

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @request.json
```

Errors are JSON: 400 malformed body, 415 not JSON, 422 failed validation (the `details` name each bad field), 413 too large, 503 no model. Request bodies and predictions are never logged.

| Variable | Purpose |
|---|---|
| `MODEL_PATH`, `METRICS_PATH`, `MODEL_META_PATH` | Override the artifact locations |
| `MODEL_VERSION` | Version reported by the API (set by the deploy workflow) |
| `GIT_COMMIT` | Commit reported by `/model-info` |
| `MAX_BODY_BYTES` | Request size limit (default 1,000,000) |

## Drift monitoring

```bash
python -m src.monitoring.monitor                                         # training period vs the latest 15% of the data
python -m src.monitoring.monitor --shift-temperature 8 --demand-factor 1.2  # controlled drift scenario
```

Writes `reports/drift_report.json` (decision, per-feature PSI and KS, periods compared) and `reports/drift_report.html` (Evidently). Exit codes: `0` no drift, `99` drift detected, `1` error. Exit code 99 is what Airflow's `BashOperator` treats as "skipped", so drift is never retried as a failure.

## BentoML

The same model and input checks are also served with BentoML (`src/serving/bento_service.py`); both servers share `src/serving/predictor.py`, so they give identical answers.

```bash
docker compose --profile bento up --build -d && docker/smoke_test_bento.sh   # http://localhost:3001
```

Details: [docs/bentoml.md](docs/bentoml.md).

## Docker

The image holds the API code, its runtime dependencies (`requirements-api.txt`) and the approved model; no data and no secrets (`.dockerignore` is an allow-list). Run `dvc pull` first.

```bash
docker compose up --build -d                  # production-like: Gunicorn, read-only container, http://localhost:8000
docker/smoke_test.sh                          # health, model-info, one valid and two invalid predictions
docker compose logs api
docker compose down

docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build   # development: Flask reloader, source mounted
docker compose --profile tracking up -d       # optional local MLflow server on http://localhost:5000
docker compose --profile monitoring up -d     # also Prometheus (:9090) and Grafana (:3000), see below
```

Without Compose:

```bash
docker build -f docker/Dockerfile.api --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) -t gridpulse-api:local .
docker run --rm -p 127.0.0.1:8000:8000 --read-only --tmpfs /tmp gridpulse-api:local
```

| Variable | Default | Purpose |
|---|---|---|
| `GUNICORN_WORKERS`, `GUNICORN_THREADS`, `GUNICORN_TIMEOUT` | 2, 2, 30 | Server sizing |
| `LOG_LEVEL` | info | Gunicorn log level |
| `MODEL_VERSION`, `GIT_COMMIT` | empty | Reported by `/model-info`; set as build arguments |

CI builds the image only after the `model-gate` job passes, runs it read-only and runs `docker/smoke_test.sh` against it.

## Monitoring (Prometheus and Grafana)

The API exports request counts, latency, predictions, the predicted-demand distribution and the model version at `GET /metrics`. The `monitoring` Compose profile adds Prometheus, which scrapes it and evaluates the alert rules in `monitoring/prometheus/alerts.yml`, and Grafana with the provisioned "GridPulse API" dashboard.

```bash
docker compose --profile monitoring up --build -d     # Prometheus http://localhost:9090, Grafana http://localhost:3000
python -m src.monitoring.traffic --minutes 5           # demonstration traffic; --bad-share 0.5 triggers an alert
```

Metrics, alerts and the demonstrations: [docs/monitoring.md](docs/monitoring.md).

## Retraining, promotion and rollback

The weekly Airflow run retrains when the inputs drift (`src/monitoring/monitor.py`) or the served model's accuracy on the latest labelled hours degrades (`src/monitoring/performance.py`). A retrained model that passes the quality gate is registered as `candidate`, and `src/models/promote.py` makes it `production` only if it beats the current production model on the same test period; the replaced model is kept as `previous`.

```bash
python -m src.monitoring.performance          # exit 0 ok, 98 degraded
python -m src.models.promote --dry-run        # would the candidate be promoted?
python -m src.models.promote --rollback       # production <-> previous
```

Details: [docs/retraining.md](docs/retraining.md).

## AWS deployment

The API runs on Amazon ECS Fargate. `aws/gridpulse-stack.yaml` (CloudFormation) creates the network, ECR repository, ECS service, CloudWatch logs and alarm, and a GitHub OIDC deploy role; `.github/workflows/deploy.yml` builds, pushes, deploys and smoke-tests after CI passes on `main`. One-time setup, rollback, stopping and costs: [docs/aws_deployment.md](docs/aws_deployment.md).

When `API_KEY` is set (it is in AWS, from SSM Parameter Store), `/predict` and `/model-info` need the header `X-API-Key`; `/health` stays open.

## Kubernetes (local)

`k8s/` runs the API image as a 2-replica Deployment behind a NodePort Service on a local [kind](https://kind.sigs.k8s.io/) cluster, with readiness and liveness probes, resource limits and a hardened, read-only pod. Setup and the scaling, restart and load-balancing demonstrations: [docs/kubernetes.md](docs/kubernetes.md).

## Orchestration (Airflow and Kubeflow Pipelines)

`pipelines/airflow/dags/gridpulse_training_dag.py` runs weekly: get data, validate, build features, check drift, and, on drift, run the Kubeflow training pipeline (`pipelines/kubeflow/`: split, train three models, select and gate, package); a candidate that passes the gate is registered in MLflow. Setup, the three Python environments and the demonstrations: [docs/pipelines.md](docs/pipelines.md).
