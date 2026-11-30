"""Live accuracy check (Step 15): how well does the served model predict the latest hours?

Actual demand for an hour is known once the hour has passed, so after ingestion and
preprocessing the newest rows of the feature table are ground truth. This scores the
model the API serves (models/model.joblib, from DVC) on the latest hours and compares
the error with the test error recorded when the model was trained
(reports/train_metrics.json). Drift (src/monitoring/monitor.py) asks whether the inputs
changed; this asks whether the predictions got worse, which drift alone cannot tell
(section 11.3 of the report).

    python -m src.monitoring.performance                       # the latest 168 hours
    python -m src.monitoring.performance --hours 72
    python -m src.monitoring.performance --demand-factor 1.2   # simulate actual demand 20% above
                                                               # what the inputs suggest

Degraded when the window's RMSE is more than MAX_RMSE_RATIO (1.5) times the recorded test
RMSE, or its R2 falls below the quality gate's min_r2. One week of hourly data is noisy,
hence the margin. Writes reports/performance_report.json.

Exit codes (like the drift check, so Airflow can tell them apart):
    0   accuracy as expected
    98  degraded: the Airflow DAG retrains
    1   error
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.features.preprocessing import TARGET
from src.models.evaluate import compute_metrics
from src.serving import model_loader
from src.utils.config import PROJECT_ROOT, load_config

log = logging.getLogger("gridpulse.performance")
ROOT = Path(PROJECT_ROOT)
MAX_RMSE_RATIO = 1.5
EXIT_OK, EXIT_DEGRADED, EXIT_ERROR = 0, 98, 1
REPORT = ROOT / "reports" / "performance_report.json"


def latest_window(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")
    end = df["timestamp"].max()
    return df[df["timestamp"] > end - pd.Timedelta(hours=hours)].reset_index(drop=True)


def check(model, features: list[str], window: pd.DataFrame, reference: dict, min_r2: float,
          max_rmse_ratio: float = MAX_RMSE_RATIO) -> dict:
    metrics = compute_metrics(window[TARGET], model.predict(window[features]))
    ratio = metrics["rmse"] / reference["rmse"]
    reasons = []
    if ratio > max_rmse_ratio:
        reasons.append(f"RMSE {metrics['rmse']:.1f} is {ratio:.2f} x the test RMSE "
                       f"{reference['rmse']:.1f} (limit {max_rmse_ratio:g} x)")
    if metrics["r2"] < min_r2:
        reasons.append(f"R2 {metrics['r2']:.4f} below the quality gate {min_r2}")
    return {"degraded": bool(reasons), "reasons": reasons, "window": metrics,
            "reference_test": {k: reference[k] for k in ("r2", "rmse", "mae", "mape") if k in reference},
            "rmse_ratio": ratio, "max_rmse_ratio": max_rmse_ratio, "min_r2": min_r2,
            "rows": len(window), "start": str(window["timestamp"].min()),
            "end": str(window["timestamp"].max())}


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Score the served model on the latest labelled hours")
    ap.add_argument("--hours", type=int, default=168)
    ap.add_argument("--features-path", default=str(ROOT / cfg["data"]["processed_path"]))
    ap.add_argument("--model-path", default=str(model_loader.DEFAULT_MODEL_PATH))
    ap.add_argument("--metrics-path", default=str(model_loader.DEFAULT_METRICS_PATH))
    ap.add_argument("--min-r2", type=float, default=cfg["model"]["min_r2"])
    ap.add_argument("--max-rmse-ratio", type=float, default=MAX_RMSE_RATIO)
    ap.add_argument("--demand-factor", type=float, default=1.0,
                    help="multiply the actual demand (simulation of a changed relationship)")
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args(argv)
    try:
        if args.hours < 24:
            raise ValueError("--hours must be at least 24")
        loaded = model_loader.load(Path(args.model_path), Path(args.metrics_path))
        reference = json.loads(Path(args.metrics_path).read_text()).get("test")
        if not reference or "rmse" not in reference:
            raise ValueError(f"no test metrics recorded in {args.metrics_path}")
        window = latest_window(pd.read_parquet(args.features_path), args.hours)
        if len(window) < 24:
            raise ValueError(f"only {len(window)} rows in the window")
        if args.demand_factor != 1.0:
            window[TARGET] = window[TARGET] * args.demand_factor
        result = check(loaded.model, loaded.features, window, reference, args.min_r2,
                       args.max_rmse_ratio)
    except (ValueError, KeyError, FileNotFoundError, model_loader.ModelNotAvailable) as exc:
        log.error("%s", exc)
        return EXIT_ERROR
    result.update(model_version=loaded.version, demand_factor=args.demand_factor,
                  checked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return EXIT_DEGRADED if result["degraded"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
