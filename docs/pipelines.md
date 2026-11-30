# Orchestration: Airflow and Kubeflow Pipelines

Two tools, two jobs (spec 3.4 and 3.11):

- **Airflow** schedules and controls the workflow: get the data, validate it, build the
  features, check for input drift, decide whether to retrain, run the training pipeline,
  and register the candidate only if it passed the quality gate. It owns retries,
  scheduling and the conditional steps.
- **Kubeflow Pipelines (KFP)** expresses the ML training itself as a graph of components
  that pass datasets and models to each other: split, train three models, select and
  gate, package the candidate.

```
Airflow DAG gridpulse_training (weekly, retries 2)
  get_raw_data ─► validate ─► build_features ─► check_drift ─► decide_retraining
                                                                 ├─► skip_training            (no drift)
                                                                 └─► run_training_pipeline    (drift or force_retrain)
                                                                        │   KFP pipeline gridpulse-training
                                                                        │     A split ─► B train ×3 ─► C select + gate ─► D package
                                                                        └─► gate_result ─┬─► register_candidate (PASS: MLflow alias "candidate")
                                                                                         └─► gate_failed        (FAIL: current model kept)
```

## Why three Python environments

`kfp` and `apache-airflow` pin libraries (protobuf, SQLAlchemy and others) differently from
Feast, DVC and MLflow in `requirements.txt`. Each tool therefore gets its own environment,
and each Airflow task runs its command in the environment that owns it:

| Environment | Holds | Used by |
| --- | --- | --- |
| `.venv` (requirements.txt) | DVC, validation, features, drift, MLflow | `get_raw_data`, `validate`, `build_features`, `check_drift`, `register_candidate` |
| `.venv-pipeline` (requirements-pipeline.txt) | kfp and the training libraries, same pins | `run_training_pipeline` and the KFP components |
| `~/airflow-venv` | Apache Airflow | the scheduler and the branching decisions |

## Why the pipeline runs with KFP's local runner

A Kubeflow Pipelines installation on Kubernetes pulls several GB of container images
(API server, UI, metadata store, MySQL, MinIO, Argo), which is impractical on the team's
connection. The spec allows a cost-conscious environment for this part. The pipeline
therefore runs with `kfp.local` and the `SubprocessRunner`: the same components, the same
artifact passing between them, without the cluster. Two consequences:

- KFP's local mode does not support `dsl.Condition`/`dsl.If` or `ParallelFor`, and ignores
  retries and resource limits. So the conditional steps and retries live in Airflow; the
  three training tasks are written as three tasks that depend only on the split, which a
  cluster would run in parallel.
- The same pipeline is compiled to `pipelines/kubeflow/compiled_pipeline.yaml`, the file a
  Kubeflow cluster accepts. `python -m pipelines.kubeflow.run --host <KFP endpoint>`
  submits it. On a cluster the components would need the image `gridpulse-ml:latest`
  (this repository plus requirements-pipeline.txt); that path is not exercised in this
  project.

## 1. Pipeline environment (once)

```bash
cd ~/projects/<clone>/GridPulse
uv venv .venv-pipeline --python 3.12 --seed
.venv-pipeline/bin/pip install -r requirements-pipeline.txt    # mostly from the pip cache
.venv-pipeline/bin/python -c "import kfp; print('kfp', kfp.__version__)"
```

## 2. Compile and run the pipeline on its own

```bash
dvc pull                                                         # feature table (project .venv)
.venv-pipeline/bin/python -m pipelines.kubeflow.pipeline_definition   # writes compiled_pipeline.yaml
.venv-pipeline/bin/python -m pipelines.kubeflow.run                   # runs it locally
cat reports/pipeline_status.json
ls models/candidate/                     # model.joblib, train_metrics.json, pipeline_result.json
.venv-pipeline/bin/python -m pipelines.kubeflow.run --min-r2 0.999    # gate-failure demonstration
```

The run log shows each component starting and finishing, and where its artifacts were
written (`reports/kfp_outputs/`). With the real data the pipeline must reproduce
`src/models/train.py`: XGBoost selected, validation R² 0.9844, test R² 0.9753
(`tests/test_pipeline_steps.py::test_pipeline_reproduces_train_py_on_the_real_data`).

## 3. Airflow (once)

```bash
uv venv ~/airflow-venv --python 3.12 --seed
~/airflow-venv/bin/pip install "apache-airflow>=3,<4"
```

Each time you use it:

```bash
export AIRFLOW_HOME=~/airflow
export AIRFLOW__CORE__DAGS_FOLDER=$PWD/pipelines/airflow/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export GRIDPULSE_REPO=$PWD
~/airflow-venv/bin/airflow dags list-import-errors        # should list nothing
~/airflow-venv/bin/airflow tasks list gridpulse_training
```

**Run the whole DAG once in the terminal** (no scheduler needed; good for evidence):

```bash
~/airflow-venv/bin/airflow dags test gridpulse_training
```

**Or with the web UI** (scheduling, the graph view, retries, logs per task):

```bash
~/airflow-venv/bin/airflow standalone        # prints the admin password; UI on http://localhost:8080
```

Then open the DAG `gridpulse_training`, switch it on, and use **Trigger** (optionally with
`force_retrain` or `fetch_new_data`). The **Graph** view shows which branch ran.

## Demonstrations for the report

| What | How |
| --- | --- |
| End-to-end run from one trigger | `airflow dags test gridpulse_training` or Trigger in the UI |
| Conditional execution (drift) | On the real data drift is detected (section 11.2 of the report), so `run_training_pipeline` runs and `skip_training` is skipped |
| Conditional execution (gate) | Set `min_r2: 0.999` in configs/pipeline_config.yaml for one run (or run the pipeline with `--min-r2 0.999`): `gate_failed` runs and nothing is registered. Restore with `git checkout configs/pipeline_config.yaml` |
| Retries | Every task has `retries=2`; the UI shows "try 2 of 3" when a task fails once (for example with the network off during `get_raw_data`) |
| Component outputs feeding later stages | The KFP run log and `reports/kfp_outputs/`: the split's datasets feed the three training tasks; their models feed the gate; the gate's selected model, report and PASS/FAIL feed packaging |
| Scheduling | `schedule="@weekly"`, `catchup=False`; the UI shows the next run |
