"""Shared model definitions, data split and defaults for tune.py and train.py."""
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.features.preprocessing import time_split

SEED = 42
ID_COLS = ["region", "timestamp"]

DEFAULTS = {
    "xgboost": {
        "n_estimators": 400, "learning_rate": 0.05, "max_depth": 6,
        "subsample": 0.8, "colsample_bytree": 0.8,
    },
    "lightgbm": {
        "n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
    },
    "random_forest": {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 5},
}
MODEL_NAMES = list(DEFAULTS)


def make_model(name, params=None):
    if name not in DEFAULTS:
        raise ValueError(f"unknown model: {name}")
    p = {**DEFAULTS[name], **(params or {})}
    if name == "xgboost":
        return XGBRegressor(random_state=SEED, n_jobs=-1, **p)
    if name == "lightgbm":
        return lgb.LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1, **p)
    if name == "random_forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **p)
    raise ValueError(f"unknown model: {name}")


def load_splits(cfg):
    """Feast training data, split chronologically with the shared time_split."""
    # imported here so the rest of this module (make_model, xy) works without Feast,
    # for example inside the Kubeflow pipeline's components
    from feature_store.retrieve import get_training_data

    s = cfg["split"]
    return time_split(get_training_data(), s["train_frac"], s["val_frac"])


def xy(df, target):
    return df.drop(columns=ID_COLS + [target]), df[target]