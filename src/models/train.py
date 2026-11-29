"""Train the three models with tuned parameters, select one, enforce the gate, track in MLflow.

Selection is size-aware: models within RMSE_TOLERANCE of the best validation RMSE count as
equivalent and the smallest saved file wins. The test set is scored once, for the selected
model only, after selection. If the gate fails nothing is saved or registered (exit 1).
"""
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import joblib
import pandas as pd

from src.models import tracking
from src.models.baseline import score_baseline
from src.models.common import DEFAULTS, MODEL_NAMES, SEED, load_splits, make_model, xy
from src.models.evaluate import compute_metrics, passes_gate
from src.utils.config import PROJECT_ROOT, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(PROJECT_ROOT)
PARAMS_PATH = ROOT / "configs" / "best_params.json"
RMSE_TOLERANCE = 0.02
SCORES = ("r2", "rmse", "mae", "mape")


def saved_size_mb(model, tmp_dir, name) -> float:
    path = Path(tmp_dir) / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    return path.stat().st_size / 1e6


def main() -> int:
    cfg = load_config()
    target, min_r2 = cfg["model"]["target"], float(cfg["model"]["min_r2"])
    train_df, val_df, test_df = load_splits(cfg)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        log.info("%-5s %6d rows  %s -> %s", name, len(part),
                 part["timestamp"].min(), part["timestamp"].max())
    X_train, y_train = xy(train_df, target)
    X_val, y_val = xy(val_df, target)
    X_test, y_test = xy(test_df, target)
    log.info("Features: %d", X_train.shape[1])

    tuned = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    log.info("Parameters: %s",
             "tuned (configs/best_params.json)" if tuned else "defaults (run src.models.tune)")

    baselines = {
        f"baseline_lag{k}": score_baseline(val_df, f"demand_lag_{k}") for k in (168, 24, 1)
    }
    results, fitted, params_used = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODEL_NAMES:
            params = tuned.get(name, {}).get("params", {})
            params_used[name] = {**DEFAULTS[name], **params}
            model = make_model(name, params)
            start = time.time()
            model.fit(X_train, y_train)
            m = compute_metrics(y_val, model.predict(X_val))
            m["train_secs"] = float(time.time() - start)
            m["size_mb"] = saved_size_mb(model, tmp, name)
            results[name], fitted[name] = m, model
            log.info("%-14s r2=%.4f rmse=%.1f size=%.1fMB (%.1fs)", name, m["r2"],
                     m["rmse"], m["size_mb"], m["train_secs"])

    print("\nValidation results")
    print(pd.DataFrame({**baselines, **results}).T.round(4).to_string())

    best_rmse = min(r["rmse"] for r in results.values())
    eligible = [n for n in results if results[n]["rmse"] <= best_rmse * (1 + RMSE_TOLERANCE)]
    selected = min(eligible, key=lambda n: results[n]["size_mb"])
    best = results[selected]
    best_base = max(v["r2"] for v in baselines.values())
    gate_ok = passes_gate(best, min_r2)
    base_ok = best["r2"] > best_base
    log.info("Within %.0f%% of best RMSE: %s", RMSE_TOLERANCE * 100, eligible)
    log.info("Selected: %s (val R2 %.4f, %.1f MB)", selected, best["r2"], best["size_mb"])
    log.info("Gate (R2 >= %g): %s", min_r2, "PASS" if gate_ok else "FAIL")
    log.info("Beats best baseline (R2 %.4f): %s", best_base, base_ok)
    passed = gate_ok and base_ok

    test_metrics, model_path = None, None
    if passed:
        test_metrics = compute_metrics(y_test, fitted[selected].predict(X_test))
        log.info("Test (selected model only): r2=%.4f rmse=%.1f mae=%.1f mape=%.2f",
                 *(test_metrics[k] for k in SCORES))
        # the gate must also hold on data the model was never selected on
        test_base = max(score_baseline(test_df, f"demand_lag_{k}")["r2"] for k in (168, 24, 1))
        passed = passes_gate(test_metrics, min_r2) and test_metrics["r2"] > test_base
        log.info("Gate on the test set (R2 >= %g and beats best baseline %.4f): %s",
                 min_r2, test_base, "PASS" if passed else "FAIL")
    if passed:
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "reports").mkdir(exist_ok=True)
        model_path = ROOT / "models" / "model.joblib"
        joblib.dump(fitted[selected], model_path, compress=3)
        (ROOT / "reports" / "train_metrics.json").write_text(json.dumps({
            "selected": selected, "within_tolerance": eligible,
            "validation": {**baselines, **results}, "test": test_metrics,
            "features": list(X_train.columns),
        }, indent=2))
        log.info("Saved models/model.joblib (%.1f MB) and reports/train_metrics.json",
                 model_path.stat().st_size / 1e6)
    else:
        log.error("Quality gate failed: model not saved or registered")

    if tracking.setup():
        tracking.log_run(
            "baselines", params={"kind": "seasonal naive"},
            metrics={f"{k}_{s}": v[s] for k, v in baselines.items() for s in SCORES},
            tags={"stage": "baseline"},
        )
        for name in MODEL_NAMES:
            is_sel = passed and name == selected
            metrics = {f"val_{s}": results[name][s] for s in SCORES}
            metrics["train_secs"], metrics["size_mb"] = (
                results[name]["train_secs"], results[name]["size_mb"])
            if name == selected and test_metrics is not None:  # keep test evidence even on a failed gate
                metrics.update({f"test_{s}": test_metrics[s] for s in SCORES})
            run_id, source = tracking.log_run(
                name,
                params={"model": name, "seed": SEED, "min_r2": min_r2,
                        "rmse_tolerance": RMSE_TOLERANCE, **params_used[name]},
                metrics=metrics, features=X_train.columns,
                artifact=model_path if is_sel else None,
                tags={"stage": "train", "selected": str(is_sel),
                      "gate": "PASS" if passed else "FAIL"},
            )
            if is_sel:
                version = tracking.register(run_id, source)
                log.info("Registered %s version %s, alias '%s'",
                         tracking.MODEL_NAME, version, tracking.ALIAS)
    else:
        log.warning("MLFLOW_TRACKING_URI not set: tracking skipped")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())