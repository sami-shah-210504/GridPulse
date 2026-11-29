"""Tests for evaluation metrics, baselines, the quality gate and model construction."""
import json

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import score_baseline
from src.models.common import DEFAULTS, MODEL_NAMES, make_model
from src.models.evaluate import compute_metrics, passes_gate
from src.utils.config import PROJECT_ROOT, load_config


def test_metrics_for_perfect_predictions():
    y = np.array([100.0, 200.0, 300.0])
    m = compute_metrics(y, y)
    assert m["r2"] == pytest.approx(1.0)
    assert m["rmse"] == m["mae"] == m["mape"] == 0.0


def test_metrics_known_values():
    # errors are +10 and -10 on true values 100 and 200
    m = compute_metrics([100.0, 200.0], [110.0, 190.0])
    assert m["rmse"] == pytest.approx(10.0)
    assert m["mae"] == pytest.approx(10.0)
    assert m["mape"] == pytest.approx(7.5)  # mean(10/100, 10/200) * 100
    assert m["r2"] == pytest.approx(0.96)  # 1 - 200 / 5000


def test_quality_gate_threshold():
    assert passes_gate({"r2": 0.96}, 0.95)
    assert passes_gate({"r2": 0.95}, 0.95)  # the boundary passes
    assert not passes_gate({"r2": 0.94}, 0.95)


def test_configured_gate_is_above_the_naive_baseline():
    # the previous-hour baseline scored R2 0.9357 on validation, so a lower gate lets
    # through a model that is no better than copying the previous value
    assert float(load_config()["model"]["min_r2"]) > 0.9357


def test_baseline_uses_the_requested_lag_column():
    df = pd.DataFrame(
        {
            "demand_mwh": [100.0, 200.0, 300.0],
            "demand_lag_1": [100.0, 200.0, 300.0],
            "demand_lag_24": [90.0, 190.0, 290.0],
        }
    )
    assert score_baseline(df, "demand_lag_1")["rmse"] == 0.0
    assert score_baseline(df, "demand_lag_24")["rmse"] == pytest.approx(10.0)


def test_default_models_are_defined_for_every_model_name():
    assert set(MODEL_NAMES) == set(DEFAULTS) == {"xgboost", "lightgbm", "random_forest"}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_fits_and_predicts(name):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
    y = X.sum(axis=1) + rng.normal(scale=0.1, size=200)
    model = make_model(name, {"n_estimators": 20})
    model.fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (200,)
    assert np.isfinite(pred).all()
    assert compute_metrics(y, pred)["r2"] > 0.5


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        make_model("not_a_model")


def test_params_override_defaults():
    assert make_model("xgboost", {"max_depth": 3}).get_params()["max_depth"] == 3


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_tuned_parameters_in_git_are_valid(name):
    tuned = json.loads((PROJECT_ROOT / "configs" / "best_params.json").read_text())
    assert name in tuned
    params = tuned[name]["params"]
    model = make_model(name, params)
    for key, value in params.items():
        assert model.get_params()[key] == value