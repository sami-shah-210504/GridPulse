"""Run the training pipeline and record its outcome for Airflow.

    python -m pipelines.kubeflow.run                       # local: kfp.local, SubprocessRunner
    python -m pipelines.kubeflow.run --host http://...     # submit to a Kubeflow Pipelines cluster

Writes reports/pipeline_status.json with the gate decision (PASS / FAIL) and the
candidate's location; a passing candidate is in models/candidate/. Exit code 0 when
the pipeline ran (whatever the decision), non-zero when it failed to run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _args_for_pipeline(cfg: dict) -> dict:
    return {
        "repo_root": str(REPO),
        "features_path": str(REPO / cfg["data"]["processed_path"]),
        "params_path": str(REPO / "configs" / "best_params.json"),
        "out_dir": str(REPO / "models" / "candidate"),
        "train_frac": float(cfg["split"]["train_frac"]),
        "val_frac": float(cfg["split"]["val_frac"]),
        "min_r2": float(cfg["model"]["min_r2"]),
    }


def run_local(arguments: dict, pipeline_root: Path) -> str:
    from kfp import local

    from pipelines.kubeflow.pipeline_definition import training_pipeline

    # use_venv=False: components run with this environment's Python, which has the
    # project's training dependencies (requirements-pipeline.txt)
    local.init(runner=local.SubprocessRunner(use_venv=False), pipeline_root=str(pipeline_root))
    return training_pipeline(**arguments).output


def run_on_cluster(arguments: dict, host: str) -> str:
    import kfp

    from pipelines.kubeflow.pipeline_definition import COMPILED

    client = kfp.Client(host=host)
    run = client.create_run_from_pipeline_package(str(COMPILED), arguments=arguments,
                                                  run_name=f"gridpulse-{int(time.time())}")
    result = client.wait_for_run_completion(run.run_id, timeout=3600)
    state = str(getattr(result, "state", "UNKNOWN"))
    print(f"cluster run {run.run_id}: {state}")
    return "SUBMITTED" if state.upper() == "SUCCEEDED" else "FAIL"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="Kubeflow Pipelines API endpoint; omit to run locally")
    ap.add_argument("--pipeline-root", default=str(REPO / "reports" / "kfp_outputs"))
    ap.add_argument("--min-r2", type=float, help="override the gate (demonstrations only)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load((REPO / "configs" / "pipeline_config.yaml").read_text())
    arguments = _args_for_pipeline(cfg)
    if args.min_r2 is not None:
        arguments["min_r2"] = args.min_r2
    started = time.time()
    decision = run_on_cluster(arguments, args.host) if args.host else run_local(arguments, Path(args.pipeline_root))
    status = {
        "decision": decision, "mode": "cluster" if args.host else "local",
        "candidate_dir": arguments["out_dir"], "min_r2": arguments["min_r2"],
        "duration_secs": round(time.time() - started, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = REPO / "reports" / "pipeline_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
