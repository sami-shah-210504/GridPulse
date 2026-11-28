"""Hyperparameter search with time-series CV on the training set only.

Validation and test data are never touched here. Best parameters are written to
configs/best_params.json (tracked in Git) so training is reproducible from a clone.
"""
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.models import tracking
from src.models.common import MODEL_NAMES, SEED, load_splits, make_model, xy
from src.utils.config import PROJECT_ROOT, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

OUT_PATH = Path(PROJECT_ROOT) / "configs" / "best_params.json"
N_ITER = 12
N_SPLITS = 4
CV_TEST_SIZE = 2000  # equal-size folds, each trains on >= 4000 rows

SPACES = {
    "xgboost": {
        "n_estimators": [200, 400, 600], "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [4, 6, 8], "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0], "min_child_weight": [1, 5, 10],
    },
    "lightgbm": {
        "n_estimators": [200, 400, 600], "learning_rate": [0.03, 0.05, 0.1],
        "num_leaves": [15, 31, 63], "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0], "min_child_samples": [10, 20, 40],
    },
    "random_forest": {
        "n_estimators": [100, 200], "max_depth": [10, 16, 24],
        "min_samples_leaf": [2, 5, 10], "max_features": [0.5, 0.8, 1.0],
    },
}


def main() -> int:
    cfg = load_config()
    train_df, _, _ = load_splits(cfg)
    X, y = xy(train_df, cfg["model"]["target"])
    log.info("Tuning on %d training rows, %d features", len(X), X.shape[1])
    tracked = tracking.setup()
    if not tracked:
        log.warning("MLFLOW_TRACKING_URI not set: tracking skipped")

    out = {}
    for name in MODEL_NAMES:
        start = time.time()
        search = RandomizedSearchCV(
            make_model(name), SPACES[name], n_iter=N_ITER,
            cv=TimeSeriesSplit(n_splits=N_SPLITS, test_size=CV_TEST_SIZE),
            scoring="neg_root_mean_squared_error",
            random_state=SEED, n_jobs=1, refit=False,
        )
        search.fit(X, y)
        best = pd.DataFrame(search.cv_results_).loc[search.best_index_]
        secs = time.time() - start
        out[name] = {
            "params": search.best_params_,
            "cv_rmse": -float(best["mean_test_score"]),
            "cv_rmse_std": float(best["std_test_score"]),
        }
        log.info("%-14s cv_rmse=%.1f (+/- %.1f) in %.0fs  %s", name,
                 out[name]["cv_rmse"], out[name]["cv_rmse_std"], secs, search.best_params_)
        if tracked:
            tracking.log_run(
                f"tune-{name}",
                params={"model": name, "n_iter": N_ITER, "cv_splits": N_SPLITS,
                        **search.best_params_},
                metrics={"cv_rmse": out[name]["cv_rmse"],
                         "cv_rmse_std": out[name]["cv_rmse_std"], "search_secs": secs},
                tags={"stage": "tune"},
            )

    OUT_PATH.write_text(
        json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    )
    log.info("Wrote %s", OUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())