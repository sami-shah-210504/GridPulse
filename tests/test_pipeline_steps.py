"""Training pipeline steps (src/pipeline/steps.py), the Kubeflow wrapper and the Airflow DAG.

Synthetic-data tests run everywhere; the reproduction test needs `dvc pull`; the
Kubeflow and Airflow checks are static, or run when those packages are installed.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features import preprocessing as pp
from src.pipeline import steps
from src.utils.config import PROJECT_ROOT, load_config

ROOT = Path(PROJECT_ROOT)
CFG = load_config()
FAST = {"n_estimators": 20}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipe")
    n = 60 * 24
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"timestamp": ts})
    raw[pp.TARGET] = 20000 + 3000 * np.sin(2 * np.pi * (ts.hour - 14) / 24) + rng.normal(0, 100, n)
    for col in pp.WEATHER_COLS:
        raw[col] = 10.0
    pp.build_features(raw, CFG).to_parquet(d / "features.parquet", index=False)
    info = steps.split(d / "features.parquet", 0.7, 0.15, d / "train.parquet", d / "val.parquet", d / "test.parquet")
    models = {m: d / f"{m}.joblib" for m in steps.MODEL_NAMES}
    for name, path in models.items():
        steps.train(name, d / "train.parquet", d / "val.parquet", path, FAST)
    return d, info, models


def test_split_is_chronological_and_complete(table):
    d, info, _ = table
    parts = [pd.read_parquet(d / f"{p}.parquet") for p in ("train", "val", "test")]
    assert [len(p) for p in parts] == [info[k]["rows"] for k in ("train", "val", "test")]
    assert parts[0]["timestamp"].max() < parts[1]["timestamp"].min()
    assert parts[1]["timestamp"].max() < parts[2]["timestamp"].min()
    full = pd.read_parquet(d / "features.parquet")
    a, b, c = pp.time_split(full.sort_values("timestamp"), 0.7, 0.15)
    assert (len(a), len(b), len(c)) == tuple(len(p) for p in parts)


def test_train_saves_a_model_and_validation_metrics(table):
    d, _, _models = table
    metrics = steps.train("lightgbm", d / "train.parquet", d / "val.parquet", d / "again.joblib", FAST)
    # 20 trees at LightGBM's default learning rate (0.05) underfit on purpose for speed;
    # this checks that a model is saved and scored, not its quality
    assert (d / "again.joblib").exists() and metrics["r2"] > 0.5
    assert {"rmse", "mae", "mape", "size_mb", "train_secs"} <= set(metrics)
    with pytest.raises(ValueError):
        steps.train("not_a_model", d / "train.parquet", d / "val.parquet", d / "x.joblib")


def test_select_and_gate_pass_and_package(table, tmp_path):
    d, _, models = table
    result = steps.select_and_gate(models, d / "val.parquet", d / "test.parquet", min_r2=0.9)
    assert result["decision"] == "PASS" and result["selected"] in result["within_tolerance"]
    best = result["validation"][result["selected"]]
    assert best["rmse"] <= min(result["validation"][m]["rmse"] for m in models) * 1.02
    assert result["test"]["r2"] > result["best_baseline_r2"]["test"]
    out = steps.package(models[result["selected"]], result, tmp_path / "cand")
    written = json.loads((tmp_path / "cand" / "train_metrics.json").read_text())
    assert out.exists() and written["selected"] == result["selected"]
    assert written["features"] == pp.get_feature_columns(pd.read_parquet(d / "features.parquet"))


def test_gate_failure_writes_no_model(table, tmp_path):
    d, _, models = table
    result = steps.select_and_gate(models, d / "val.parquet", d / "test.parquet", min_r2=0.99999)
    assert result["decision"] == "FAIL" and result["reason"].startswith("validation")
    assert result["test"] is None                                  # test set never scored
    assert steps.package(models[result["selected"]], result, tmp_path / "cand") is None
    assert sorted(p.name for p in (tmp_path / "cand").iterdir()) == ["pipeline_result.json"]


def test_a_failed_run_removes_the_previous_candidate(table, tmp_path):
    d, _, models = table
    passed = steps.select_and_gate(models, d / "val.parquet", d / "test.parquet", min_r2=0.9)
    steps.package(models[passed["selected"]], passed, tmp_path / "cand")
    assert (tmp_path / "cand" / "model.joblib").exists()
    failed = steps.select_and_gate(models, d / "val.parquet", d / "test.parquet", min_r2=0.99999)
    steps.package(models[failed["selected"]], failed, tmp_path / "cand")
    assert sorted(p.name for p in (tmp_path / "cand").iterdir()) == ["pipeline_result.json"]
    assert json.loads((tmp_path / "cand" / "pipeline_result.json").read_text())["decision"] == "FAIL"


def test_same_rules_as_train_py():
    from src.models import train
    assert steps.RMSE_TOLERANCE == train.RMSE_TOLERANCE


def test_tuned_params_are_read_from_best_params_json():
    params = steps.tuned_params(ROOT / "configs" / "best_params.json", "xgboost")
    assert params == json.loads((ROOT / "configs" / "best_params.json").read_text())["xgboost"]["params"]
    assert steps.tuned_params(None, "xgboost") == {}


def _pins(name):
    out = {}
    for line in (ROOT / name).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            k, v = line.split("==")
            out[k.lower()] = v
    return out


def test_pipeline_environment_uses_the_project_pins():
    full, pipe = _pins("requirements.txt"), _pins("requirements-pipeline.txt")
    shared = set(pipe) & set(full)
    assert {"pandas", "numpy", "scikit-learn", "xgboost", "lightgbm"} <= shared
    assert {k: pipe[k] for k in shared} == {k: full[k] for k in shared}


ARTIFACTS = [ROOT / "reports" / "train_metrics.json", ROOT / CFG["data"]["processed_path"]]


@pytest.mark.skipif(not all(p.exists() for p in ARTIFACTS), reason="run dvc pull")
def test_pipeline_reproduces_train_py_on_the_real_data(tmp_path):
    """The staged pipeline must select the same model with the same scores as train.py."""
    rec = json.loads((ROOT / "reports" / "train_metrics.json").read_text())
    s = CFG["split"]
    steps.split(ARTIFACTS[1], s["train_frac"], s["val_frac"], tmp_path / "tr.parquet",
                tmp_path / "va.parquet", tmp_path / "te.parquet")
    models = {}
    for name in steps.MODEL_NAMES:
        models[name] = tmp_path / f"{name}.joblib"
        steps.train(name, tmp_path / "tr.parquet", tmp_path / "va.parquet", models[name],
                    steps.tuned_params(ROOT / "configs" / "best_params.json", name))
    result = steps.select_and_gate(models, tmp_path / "va.parquet", tmp_path / "te.parquet",
                                   float(CFG["model"]["min_r2"]))
    assert result["selected"] == rec["selected"] and result["decision"] == "PASS"
    for name in steps.MODEL_NAMES:
        assert result["validation"][name]["r2"] == pytest.approx(rec["validation"][name]["r2"], rel=1e-6)
    assert result["test"]["rmse"] == pytest.approx(rec["test"]["rmse"], rel=1e-6)
    assert result["features"] == rec["features"]


# --- Kubeflow and Airflow ----------------------------------------------------------

COMPILED = ROOT / "pipelines" / "kubeflow" / "compiled_pipeline.yaml"
DAG_FILE = ROOT / "pipelines" / "airflow" / "dags" / "gridpulse_training_dag.py"


@pytest.mark.skipif(not COMPILED.exists(), reason="compile with: python -m pipelines.kubeflow.pipeline_definition")
def test_compiled_pipeline_has_the_four_stages():
    spec = yaml.safe_load(COMPILED.read_text())
    tasks = spec["root"]["dag"]["tasks"]
    names = {t["taskInfo"]["name"] for t in tasks.values()}
    assert names == {"A: split train / val / test", "B: train xgboost", "B: train lightgbm",
                     "B: train random_forest", "C: select model and quality gate", "D: package candidate"}
    gate = next(t for t in tasks.values() if t["taskInfo"]["name"].startswith("C:"))
    assert set(gate["dependentTasks"]) >= {k for k, t in tasks.items() if t["taskInfo"]["name"].startswith("B:")}


def test_dag_retries_schedule_and_branches_statically():
    src = DAG_FILE.read_text()
    tree = ast.parse(src)
    assert '"retries": 2' in src and 'schedule="@weekly"' in src and "catchup=False" in src
    funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"decide_retraining", "gate_result"} <= funcs
    for task in ("get_raw_data", "validate", "build_features", "check_drift", "check_performance",
                 "decide_retraining", "run_training_pipeline", "gate_result", "register_candidate",
                 "promote_candidate", "gate_failed", "skip_training", "done"):
        assert f'"{task}"' in src, task


def test_dag_loads_in_airflow():
    pytest.importorskip("airflow")
    from airflow.models import DagBag
    bag = DagBag(dag_folder=str(DAG_FILE.parent), include_examples=False)
    assert not bag.import_errors, bag.import_errors
    dag = bag.get_dag("gridpulse_training")
    assert dag.get_task("decide_retraining").downstream_task_ids == {"run_training_pipeline", "skip_training"}
    assert dag.get_task("gate_result").downstream_task_ids == {"register_candidate", "gate_failed"}
    assert dag.get_task("register_candidate").downstream_task_ids == {"promote_candidate"}
    assert dag.get_task("decide_retraining").upstream_task_ids == {"check_drift", "check_performance"}
