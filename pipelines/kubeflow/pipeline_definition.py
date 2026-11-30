"""The GridPulse training pipeline (Kubeflow Pipelines v2).

    split_data ──► train_model(xgboost) ───────┐
               ├─► train_model(lightgbm) ──────┼─► select_and_gate ─► package_candidate
               └─► train_model(random_forest) ─┘        (PASS/FAIL)

The three training tasks depend only on the split, so a cluster runs them in parallel.
The gate's PASS/FAIL is the pipeline's output; the Airflow DAG branches on it.

    python -m pipelines.kubeflow.pipeline_definition      # compile to compiled_pipeline.yaml
"""
import argparse
from pathlib import Path

from kfp import compiler, dsl

from pipelines.kubeflow.components import (
    package_candidate,
    select_and_gate,
    split_data,
    train_model,
)

MODELS = ("xgboost", "lightgbm", "random_forest")
COMPILED = Path(__file__).with_name("compiled_pipeline.yaml")


@dsl.pipeline(name="gridpulse-training",
              description="Split, train three models, select and gate, package the candidate.")
def training_pipeline(repo_root: str, features_path: str, params_path: str, out_dir: str,
                      train_frac: float = 0.70, val_frac: float = 0.15,
                      min_r2: float = 0.95, rmse_tolerance: float = 0.02) -> str:
    split = split_data(repo_root=repo_root, features_path=features_path,
                       train_frac=train_frac, val_frac=val_frac)
    split.set_display_name("A: split train / val / test")
    trained = {}
    for name in MODELS:
        task = train_model(repo_root=repo_root, model_name=name, params_path=params_path,
                           train=split.outputs["train"], val=split.outputs["val"])
        task.set_display_name(f"B: train {name}")
        task.set_cpu_limit("2").set_memory_limit("4G")   # cluster only; ignored locally
        trained[name] = task
    gate = select_and_gate(repo_root=repo_root, min_r2=min_r2, rmse_tolerance=rmse_tolerance,
                           xgboost=trained["xgboost"].outputs["model"],
                           lightgbm=trained["lightgbm"].outputs["model"],
                           random_forest=trained["random_forest"].outputs["model"],
                           val=split.outputs["val"], test=split.outputs["test"])
    gate.set_display_name("C: select model and quality gate")
    package = package_candidate(repo_root=repo_root, out_dir=out_dir,
                                decision=gate.outputs["Output"],
                                selected=gate.outputs["selected"], report=gate.outputs["report"])
    package.set_display_name("D: package candidate")
    return package.output


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Compile the pipeline to KFP's YAML format")
    ap.add_argument("--out", default=str(COMPILED))
    args = ap.parse_args(argv)
    compiler.Compiler().compile(training_pipeline, package_path=args.out)
    print(f"compiled {args.out}")


if __name__ == "__main__":
    main()
