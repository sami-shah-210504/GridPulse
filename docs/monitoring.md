# Monitoring: Prometheus, Grafana and alerts

The API reports its own health and behaviour as Prometheus metrics, Prometheus collects
them and evaluates alert rules, and Grafana shows them on a dashboard. Input drift is
checked separately by the Evidently job (`src/monitoring/monitor.py`, section on drift in
the README), which Airflow runs before every retraining decision.

```
API (Gunicorn, 2 workers) --GET /metrics every 5 s--> Prometheus --> alert rules (alerts.yml)
                                                          |
                                                          '--> Grafana dashboard "GridPulse API"
```

## What the API exports (`GET /metrics`)

| Metric | Type | Labels | Use |
| --- | --- | --- | --- |
| `gridpulse_http_requests_total` | counter | `endpoint` (route template), `method`, `status` | Traffic, error rate, rejected requests |
| `gridpulse_http_request_duration_seconds` | histogram | `endpoint` | Latency percentiles |
| `gridpulse_predictions_total` | counter | | Rows predicted |
| `gridpulse_predicted_demand_mwh` | histogram | | Distribution of the model's output (MWh) |
| `gridpulse_model_info` | gauge (1) | `version`, `algorithm` | Which model is serving |
| `gridpulse_model_loaded` | gauge | | 0 when the API runs without a model |
| `gridpulse_process_cpu_seconds_total` | counter | | CPU time of the Gunicorn master and workers (resource use) |
| `gridpulse_process_resident_memory_bytes` | gauge | | Their resident memory |
| `gridpulse_processes` | gauge | | Master plus workers (3 expected) |

- `endpoint` is the route (`/predict`), never the raw URL; unknown paths are counted as
  `unmatched`, so scanners cannot create unbounded label values.
- Scrapes of `/metrics` itself are not counted, and successful `/health` and `/metrics`
  calls are no longer logged (probes and scrapes every few seconds buried the real
  requests). A failing `/health` is still logged.
- No request data, prediction values per request or API keys appear in the metrics.
  `/metrics` is open, like `/health`, so Prometheus needs no key.
- Gunicorn runs two worker processes. `docker/gunicorn.conf.py` sets
  `PROMETHEUS_MULTIPROC_DIR` (in `/dev/shm`) before the workers start, each worker writes
  its values there, and one scrape returns the sum over all workers. The smoke test checks
  this in the real container.

## Run it locally

Needs the model (`dvc pull`) and Docker. The first start downloads the Prometheus
(about 130 MB) and Grafana (about 200 MB) images.

```bash
docker compose --profile monitoring up --build -d
docker compose ps                                   # api (healthy), prometheus, grafana
```

| | URL | Login |
| --- | --- | --- |
| API | http://localhost:8000 | none locally |
| Prometheus | http://localhost:9090 (Status > Targets, Alerts) | none |
| Grafana | http://localhost:3000 (dashboard "GridPulse API", folder GridPulse) | `admin` / `admin`, then choose a new password; or set `GRAFANA_ADMIN_PASSWORD` in `.env` |

All three are bound to 127.0.0.1. Check the configuration with Prometheus' own tool:

```bash
docker compose --profile monitoring run --rm --entrypoint promtool prometheus check config /etc/prometheus/prometheus.yml
```

### Traffic for the dashboard

```bash
python -m src.monitoring.traffic --minutes 5                       # valid requests, about 5 per second
python -m src.monitoring.traffic --minutes 5 --demand-factor 0.8   # lower recent demand: predicted demand drops
```

### Alert demonstrations

| Alert | How to trigger it | Fires after |
| --- | --- | --- |
| `GridPulseManyRejectedRequests` | `python -m src.monitoring.traffic --minutes 4 --bad-share 0.5` | about 2 to 3 minutes |
| `GridPulseApiDown` | `docker compose stop api`, then `docker compose start api` to resolve | about 1 minute |

Watch http://localhost:9090/alerts: an alert is *pending* while its condition holds and
*firing* once it has held for the rule's `for` time. The dashboard's "Firing alerts"
panel counts them. The other rules (server errors above 5%, p95 latency above 0.5 s, no
model loaded, average prediction outside 12,000 to 35,000 MWh) are defined the same way.

```bash
docker compose --profile monitoring down          # add -v to also delete the stored metrics and Grafana data
```

## Other deployments

- **Kubernetes:** the pods carry the `prometheus.io/scrape`, `port` and `path`
  annotations, which a Prometheus with Kubernetes service discovery uses. No Prometheus
  runs in the kind cluster.
- **AWS:** `/metrics` is served by the ECS task too. The deployment monitors CPU with a
  CloudWatch alarm and keeps the request logs in CloudWatch Logs; scraping `/metrics`
  there would need Amazon Managed Prometheus or the CloudWatch agent, which this project
  does not set up to stay within the free plan.

## Limitations

- Alerts are visible in Prometheus and Grafana but not sent anywhere: that needs
  Alertmanager with an email or chat receiver.
- Model accuracy is not monitored live: actual demand arrives hours later and is not fed
  back to the API. The quality gate and the drift job cover accuracy and inputs at
  training time; comparing live predictions with actuals belongs with Step 15.
