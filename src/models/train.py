"""Compare baselines and three models on validation data from Feast.

Split sizes, target and the quality gate come from configs/pipeline_config.yaml,
and the split is the shared time_split from preprocessing. The test set is split
off but not used here. If the best model fails the gate, nothing is saved and the
script exits non-zero.
"""
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from feature_store.retrieve import get_training_data
from src.features.preprocessing import time_split
from src.models.baseline import score_baseline
from src.models.evaluate import compute_metrics, passes_gate
from src.utils.config import PROJECT_ROOT, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

ID_COLS = ["region", "timestamp"]
SEED = 42


def build_models():
    return {
        "xgboost": XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, n_jobs=-1, early_stopping_rounds=30,
        ),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1,
        ),
    }


def fit(name, model, X_train, y_train, X_val, y_val):
    if name == "xgboost":
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif name == "lightgbm":
        model.fit(
            X_train, y_train, eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
    else:
        model.fit(X_train, y_train)
    return model


def main() -> int:
    cfg = load_config()
    target = cfg["model"]["target"]
    min_r2 = float(cfg["model"]["min_r2"])
    split = cfg["split"]

    df = get_training_data()
    train_df, val_df, test_df = time_split(df, split["train_frac"], split["val_frac"])
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        log.info("%-5s %6d rows  %s -> %s", name, len(part),
                 part["timestamp"].min(), part["timestamp"].max())

    drop = ID_COLS + [target]
    X_train, y_train = train_df.drop(columns=drop), train_df[target]
    X_val, y_val = val_df.drop(columns=drop), val_df[target]
    log.info("Features: %d", X_train.shape[1])

    baselines = {
        f"baseline_lag{k}": score_baseline(val_df, f"demand_lag_{k}") for k in (168, 24, 1)
    }
    results = dict(baselines)
    fitted = {}
    for name, model in build_models().items():
        start = time.time()
        fit(name, model, X_train, y_train, X_val, y_val)
        metrics = compute_metrics(y_val, model.predict(X_val))
        metrics["train_secs"] = float(time.time() - start)
        results[name] = metrics
        fitted[name] = model
        log.info("%-14s r2=%.4f rmse=%.1f (%.1fs)", name, metrics["r2"], metrics["rmse"],
                 metrics["train_secs"])

    print("\nValidation results")
    print(pd.DataFrame(results).T.round(4).to_string())

    best_name = max(fitted, key=lambda n: results[n]["r2"])
    best, best_model = results[best_name], fitted[best_name]
    best_base = max(v["r2"] for v in baselines.values())
    gate_ok = passes_gate(best, min_r2)
    base_ok = best["r2"] > best_base
    log.info("Best model: %s (val R2 %.4f)", best_name, best["r2"])
    log.info("Gate (R2 >= %g): %s", min_r2, "PASS" if gate_ok else "FAIL")
    log.info("Beats best baseline (R2 %.4f): %s", best_base, base_ok)
    if not (gate_ok and base_ok):
        log.error("Quality gate failed: model not saved")
        return 1

    root = Path(PROJECT_ROOT)
    (root / "models").mkdir(exist_ok=True)
    (root / "reports").mkdir(exist_ok=True)
    joblib.dump(best_model, root / "models" / "model.joblib")
    with open(root / "reports" / "train_metrics.json", "w") as f:
        json.dump({"best_model": best_name, "features": list(X_train.columns),
                   "validation": results}, f, indent=2)
    log.info("Saved models/model.joblib and reports/train_metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())