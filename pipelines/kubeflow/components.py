"""Kubeflow Pipelines components: thin wrappers around src/pipeline/steps.py.

Lightweight Python components. Each receives the repository path so it can import the
project code; artifacts (datasets, models, metrics) are files whose paths KFP assigns,
and KFP passes them from one component to the next.

Locally they run with kfp.local's SubprocessRunner in the pipeline environment
(requirements-pipeline.txt). On a Kubeflow cluster they would run in BASE_IMAGE, an
image holding this repository and the same requirements (see docs/pipelines.md).
"""
from kfp import dsl
from kfp.dsl import Artifact, Dataset, Input, Metrics, Model, Output

BASE_IMAGE = "gridpulse-ml:latest"


@dsl.component(base_image=BASE_IMAGE)
def split_data(repo_root: str, features_path: str, train_frac: float, val_frac: float,
               train: Output[Dataset], val: Output[Dataset], test: Output[Dataset]) -> str:
    """Step A: chronological train / validation / test split of the feature table."""
    import json
    import sys
    sys.path.insert(0, repo_root)
    from src.pipeline import steps

    info = steps.split(features_path, train_frac, val_frac, train.path, val.path, test.path)
    for art, name in ((train, "train"), (val, "val"), (test, "test")):
        art.metadata.update(info[name])
    return json.dumps(info)


@dsl.component(base_image=BASE_IMAGE)
def train_model(repo_root: str, model_name: str, params_path: str,
                train: Input[Dataset], val: Input[Dataset],
                model: Output[Model], metrics: Output[Metrics]):
    """Step B: fit one model with its tuned parameters and score it on validation."""
    import sys
    sys.path.insert(0, repo_root)
    from src.pipeline import steps

    params = steps.tuned_params(params_path, model_name)
    result = steps.train(model_name, train.path, val.path, model.path, params)
    model.metadata.update({"model_name": model_name, "params": params})
    for key in ("r2", "rmse", "mae", "mape", "size_mb", "train_secs"):
        metrics.log_metric(f"val_{key}", float(result[key]))


@dsl.component(base_image=BASE_IMAGE)
def select_and_gate(repo_root: str, min_r2: float, rmse_tolerance: float,
                    xgboost: Input[Model], lightgbm: Input[Model], random_forest: Input[Model],
                    val: Input[Dataset], test: Input[Dataset],
                    selected: Output[Model], report: Output[Artifact],
                    metrics: Output[Metrics]) -> str:
    """Step C: pick the model as train.py does and apply the quality gate on the
    validation and test sets. Returns PASS or FAIL."""
    import json
    import shutil
    import sys
    sys.path.insert(0, repo_root)
    from src.pipeline import steps

    paths = {"xgboost": xgboost.path, "lightgbm": lightgbm.path, "random_forest": random_forest.path}
    result = steps.select_and_gate(paths, val.path, test.path, min_r2, rmse_tolerance)
    shutil.copy(paths[result["selected"]], selected.path)
    selected.metadata.update({"model_name": result["selected"], "decision": result["decision"]})
    with open(report.path, "w") as f:
        json.dump(result, f, indent=2)
    best = result["validation"][result["selected"]]
    metrics.log_metric("val_r2", float(best["r2"]))
    metrics.log_metric("val_rmse", float(best["rmse"]))
    if result["test"]:
        metrics.log_metric("test_r2", float(result["test"]["r2"]))
        metrics.log_metric("test_rmse", float(result["test"]["rmse"]))
    return result["decision"]


@dsl.component(base_image=BASE_IMAGE)
def package_candidate(repo_root: str, out_dir: str, decision: str,
                      selected: Input[Model], report: Input[Artifact]) -> str:
    """Step D: write a passing candidate as model.joblib + train_metrics.json, the layout
    the API image and the regression tests use. A failing candidate is not written.
    Registration in MLflow is done by the Airflow DAG, which runs in the environment
    that has MLflow and the DagsHub credentials."""
    import json
    import sys
    sys.path.insert(0, repo_root)
    from src.pipeline import steps

    with open(report.path) as f:
        result = json.load(f)
    assert result["decision"] == decision
    steps.package(selected.path, result, out_dir)
    return decision
