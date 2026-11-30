"""Register the pipeline's candidate in MLflow (alias "candidate"), if it passed the gate.

    python -m src.models.register_candidate

Reads models/candidate/ (written by the Kubeflow pipeline). Runs in the project
environment, which has MLflow and the DagsHub settings in .env. Without
MLFLOW_TRACKING_URI it records the decision and skips registration.
Writes reports/registration.json.
"""
import json
import sys
from pathlib import Path

from src.utils.config import PROJECT_ROOT

ROOT = Path(PROJECT_ROOT)
CANDIDATE = ROOT / "models" / "candidate"
OUT = ROOT / "reports" / "registration.json"


def main() -> int:
    result_path = CANDIDATE / "pipeline_result.json"
    if not result_path.exists():
        print("no pipeline result in models/candidate/: run the pipeline first", file=sys.stderr)
        return 1
    result = json.loads(result_path.read_text())
    record = {"decision": result["decision"], "selected": result["selected"], "registered": False}
    if result["decision"] != "PASS":
        record["reason"] = result.get("reason")
    else:
        from src.models import tracking

        if tracking.setup():
            best = result["validation"][result["selected"]]
            metrics = {f"val_{k}": best[k] for k in ("r2", "rmse", "mae", "mape")}
            metrics.update({f"test_{k}": result["test"][k] for k in ("r2", "rmse", "mae", "mape")})
            run_id, source = tracking.log_run(
                f"pipeline-{result['selected']}",
                params={"model": result["selected"], "min_r2": result["min_r2"],
                        "rmse_tolerance": result["rmse_tolerance"], "source": "kubeflow-pipeline"},
                metrics=metrics, features=result["features"],
                artifact=CANDIDATE / "model.joblib",
                tags={"stage": "pipeline", "gate": "PASS", "selected": "True"},
            )
            record.update(registered=True, run_id=run_id,
                          version=tracking.register(run_id, source), alias=tracking.ALIAS)
        else:
            record["reason"] = "MLFLOW_TRACKING_URI not set: registration skipped"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
