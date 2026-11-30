"""GridPulse retraining DAG (Apache Airflow).

    get_raw_data ─► validate ─► build_features ─┬─► check_drift ───────┐
                                                └─► check_performance ─┴─► decide_retraining ─┬─► run_training_pipeline (Kubeflow)
                                                                                               │      └─► gate_result ─┬─► register_candidate ─► promote_candidate
                                                                                               │                       └─► gate_failed
                                                                                               └─► skip_training
                                                                                                                 all ─► done

- Schedule: weekly (and by hand: Trigger DAG, optionally with fetch_new_data / force_retrain).
- Retries: every task retries twice, 2 minutes apart; each task has a time limit.
- Conditional execution: retraining runs on input drift, on degraded accuracy on the
  latest labelled hours, or with force_retrain; the candidate is registered only if it
  passed the quality gate, and becomes production only if it beats the production model
  (src/models/promote.py). Rollback is `python -m src.models.promote --rollback`.
- Each task runs a command in the environment that owns it (three environments, so
  their pinned libraries do not clash): the project's .venv (DVC, validation, drift,
  MLflow), .venv-pipeline (Kubeflow pipeline) and Airflow's own environment.

Paths come from environment variables with defaults relative to this file:
GRIDPULSE_REPO (the repository), GRIDPULSE_PYTHON, GRIDPULSE_PIPELINE_PYTHON.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:  # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.providers.standard.operators.empty import EmptyOperator
    from airflow.providers.standard.operators.python import BranchPythonOperator
    from airflow.sdk import DAG, Param
except ImportError:  # Airflow 2
    from airflow import DAG
    from airflow.models.param import Param
    from airflow.operators.bash import BashOperator
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator

REPO = Path(os.environ.get("GRIDPULSE_REPO", Path(__file__).resolve().parents[3]))
PY = os.environ.get("GRIDPULSE_PYTHON", str(REPO / ".venv" / "bin" / "python"))
PIPELINE_PY = os.environ.get("GRIDPULSE_PIPELINE_PYTHON", str(REPO / ".venv-pipeline" / "bin" / "python"))
DVC = str(Path(PY).with_name("dvc"))
REPORTS = REPO / "reports"
EXIT_DRIFT = 99        # src.monitoring.monitor
EXIT_DEGRADED = 98     # src.monitoring.performance

default_args = {
    "owner": "gridpulse",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=45),
}


def _bash(task_id: str, command: str, **kwargs) -> BashOperator:
    return BashOperator(task_id=task_id, bash_command=f"set -euo pipefail; cd {REPO}; {command}",
                        append_env=True, **kwargs)


def decide_retraining(**context) -> str:
    """Retrain on input drift, on degraded accuracy, or when the run asks for it."""
    drift = json.loads((REPORTS / "drift_report.json").read_text())
    perf = json.loads((REPORTS / "performance_report.json").read_text())
    print(f"drift_detected={drift['drift_detected']} share={drift['share_drifted']} "
          f"drifted={drift['drifted_features']}")
    print(f"accuracy_degraded={perf['degraded']} rmse_ratio={perf['rmse_ratio']:.2f} "
          f"reasons={perf['reasons']}")
    force = bool(context["params"].get("force_retrain"))
    if force:
        print("force_retrain=True")
    retrain = force or drift["drift_detected"] or perf["degraded"]
    return "run_training_pipeline" if retrain else "skip_training"


def gate_result() -> str:
    """Register the candidate only if it passed the quality gate."""
    status = json.loads((REPORTS / "pipeline_status.json").read_text())
    print(json.dumps(status))
    return "register_candidate" if status["decision"] == "PASS" else "gate_failed"


with DAG(
    dag_id="gridpulse_training",
    description="Validate data, check drift, run the Kubeflow training pipeline, register a passing candidate",
    schedule="@weekly",
    start_date=datetime(2026, 11, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    params={
        "fetch_new_data": Param(False, type="boolean",
                                description="Download fresh data from the EIA and Open-Meteo APIs (needs EIA_API_KEY) instead of the DVC snapshot"),
        "force_retrain": Param(False, type="boolean", description="Retrain even if no drift is detected"),
    },
    tags=["gridpulse", "training"],
) as dag:
    get_raw_data = _bash(
        "get_raw_data",
        "{% if params.fetch_new_data %}"
        f"{PY} -m src.data.ingestion && {DVC} add data/raw/energy_raw.csv"
        "{% else %}"
        f"{DVC} pull data/raw/energy_raw.csv.dvc"
        "{% endif %}",
    )
    validate = _bash("validate", f"{DVC} repro validate")            # DataValidationError fails the task
    build_features = _bash("build_features", f"{DVC} repro preprocess")
    # exit 0 = no drift, 99 = drift (both fine here; the branch reads the report), 1 = error
    check_drift = _bash(
        "check_drift",
        f"code=0; {PY} -m src.monitoring.monitor --no-html || code=$?; "
        f'[ "$code" -eq 0 ] || [ "$code" -eq {EXIT_DRIFT} ]',
    )
    # exit 0 = accuracy as expected, 98 = degraded (both fine; the branch reads the report)
    check_performance = _bash(
        "check_performance",
        f"code=0; {PY} -m src.monitoring.performance || code=$?; "
        f'[ "$code" -eq 0 ] || [ "$code" -eq {EXIT_DEGRADED} ]',
    )
    decide = BranchPythonOperator(task_id="decide_retraining", python_callable=decide_retraining)
    skip_training = EmptyOperator(task_id="skip_training")
    run_pipeline = _bash("run_training_pipeline", f"{PIPELINE_PY} -m pipelines.kubeflow.run",
                         execution_timeout=timedelta(hours=1))
    gate = BranchPythonOperator(task_id="gate_result", python_callable=gate_result)
    register = _bash("register_candidate", f"{PY} -m src.models.register_candidate")
    # production changes only if the candidate beats it on the current test period
    promote = _bash("promote_candidate", f"{PY} -m src.models.promote")
    gate_failed = EmptyOperator(task_id="gate_failed")
    done = EmptyOperator(task_id="done", trigger_rule="none_failed_min_one_success")

    get_raw_data >> validate >> build_features >> [check_drift, check_performance] >> decide
    decide >> [run_pipeline, skip_training]
    run_pipeline >> gate >> [register, gate_failed]
    register >> promote
    [promote, gate_failed, skip_training] >> done
