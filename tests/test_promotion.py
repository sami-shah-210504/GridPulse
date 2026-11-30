"""Step 15 tests: promotion only of a better candidate, rollback, and the live accuracy
check. The MLflow registry is replaced by an in-memory one with the same four
operations, and the models are small ones trained on synthetic data, so no network, no
DagsHub and no data files are needed.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from src.features import preprocessing as pp
from src.models import promote as pr
from src.monitoring import performance as perf
from src.utils.config import load_config
from tests.test_api import make_raw

CFG = load_config()
FEATS = pp.build_features(make_raw(days=60, seed=3), CFG)
COLS = pp.get_feature_columns(FEATS)
TRAIN, _, TEST = pp.time_split(FEATS, 0.7, 0.15)


def fitted(model, cols=COLS):
    return model.fit(TRAIN[cols], TRAIN[pp.TARGET])


GOOD = fitted(Ridge(alpha=1.0))                                     # R2 close to 1
WEAK_COLS = ["day_of_week", "is_weekend", "month"]                 # calendar only
WEAKER = fitted(Ridge(alpha=1.0), WEAK_COLS)
USELESS = fitted(DummyRegressor())                                  # predicts the mean


class FakeRegistry:
    def __init__(self, versions, aliases=None):
        self.versions = versions                     # version -> (model, features)
        self.aliases = dict(aliases or {})
        self.tags = {}

    def version_for(self, alias):
        return self.aliases.get(alias)

    def set_alias(self, alias, version):
        assert str(version) in self.versions, version
        self.aliases[alias] = str(version)

    def tag(self, version, key, value):
        self.tags.setdefault(str(version), {})[key] = value

    def fetch(self, version):
        return self.versions[str(version)]


def registry(aliases, **extra):
    versions = {"4": (GOOD, COLS), "5": (GOOD, COLS),
                "6": (WEAKER, WEAK_COLS), "7": (USELESS, COLS)}
    versions.update(extra)
    return FakeRegistry(versions, aliases)


# --- the decision ----------------------------------------------------------------

def scored(version, rmse, r2=0.99, gate=True):
    return {"version": version, "rmse": rmse, "r2": r2, "passes_gate": gate}


@pytest.mark.parametrize("cand, prod, promoted, words", [
    (None, None, False, "no candidate"),
    (scored("5", 500), None, True, "no production"),
    (scored("5", 500), scored("5", 500), False, "already production"),
    (scored("5", 400, gate=False), scored("4", 500), False, "fails the quality gate"),
    (scored("5", 494), scored("4", 500), True, "lower than production"),       # 1.2% better
    (scored("5", 496), scored("4", 500), False, "not better"),                 # 0.8%: within noise
    (scored("5", 500), scored("4", 500), False, "not better"),                 # equal
    (scored("5", 600), scored("4", 500), False, "not better"),                 # worse
    (scored("5", 600), scored("4", 900, r2=0.90, gate=False), True, "no longer passes"),
])
def test_only_a_better_candidate_is_promoted(cand, prod, promoted, words):
    ok, reason = pr.decide(cand, prod)
    assert ok is promoted and words in reason


def test_promotion_scores_both_models_on_the_same_period():
    reg = registry({"candidate": "6", "production": "4"})
    result = pr.promote(reg, TEST, min_r2=0.5)
    ev = result["evaluation"]
    assert ev["rows"] == len(TEST) and ev["start"] == str(TEST["timestamp"].min())
    assert ev["candidate"]["version"] == "6" and ev["production"]["version"] == "4"
    assert ev["candidate"]["rmse"] > ev["production"]["rmse"]       # weaker model, same data
    assert not result["promoted"] and reg.aliases["production"] == "4" and "previous" not in reg.aliases


def test_first_promotion_and_the_previous_alias():
    reg = registry({"candidate": "5"})
    result = pr.promote(reg, TEST, min_r2=0.5)
    assert result["promoted"] and reg.aliases == {"candidate": "5", "production": "5"}
    assert "promoted_at" in reg.tags["5"] and "no production" in reg.tags["5"]["promotion_reason"]


def test_a_better_candidate_replaces_production_and_keeps_it_for_rollback():
    reg = registry({"candidate": "5", "production": "7"})      # production predicts the mean
    result = pr.promote(reg, TEST, min_r2=0.5)
    assert result["promoted"]
    assert result["before"]["production"] == "7" and result["after"]["production"] == "5"
    assert reg.aliases["previous"] == "7"


def test_an_equal_retrain_does_not_churn_production():
    # versions 4 and 5 hold the same model, as after a weekly retrain on unchanged data
    reg = registry({"candidate": "5", "production": "4"})
    result = pr.promote(reg, TEST, min_r2=0.5)
    assert not result["promoted"] and "not better" in result["reason"]
    assert reg.aliases["production"] == "4"


def test_a_candidate_failing_the_gate_is_not_promoted_even_without_production():
    reg = registry({"candidate": "7"})
    result = pr.promote(reg, TEST, min_r2=0.5)
    assert not result["promoted"] and "production" not in reg.aliases


def test_dry_run_changes_nothing():
    reg = registry({"candidate": "5", "production": "7"})
    result = pr.promote(reg, TEST, min_r2=0.5, dry_run=True)
    assert result["would_promote"] and not result["promoted"]
    assert reg.aliases == {"candidate": "5", "production": "7"} and not reg.tags


def test_no_candidate_is_an_error():
    with pytest.raises(pr.PromotionError):
        pr.promote(registry({"production": "4"}), TEST, min_r2=0.5)


def test_rollback_restores_the_previous_model_and_can_be_undone():
    reg = registry({"candidate": "5", "production": "5", "previous": "4"})
    first = pr.rollback(reg)
    assert first["after"]["production"] == "4" and first["after"]["previous"] == "5"
    assert "restored_at" in reg.tags["4"] and "rolled_back_at" in reg.tags["5"]
    pr.rollback(reg)
    assert reg.aliases["production"] == "5" and reg.aliases["previous"] == "4"


def test_rollback_without_a_previous_model_is_refused():
    with pytest.raises(pr.PromotionError):
        pr.rollback(registry({"production": "5"}))


def test_set_production_records_the_replaced_version():
    reg = registry({"production": "5"})
    pr.set_production(reg, "4")
    assert reg.aliases["production"] == "4" and reg.aliases["previous"] == "5"
    pr.set_production(reg, "4")                       # the same again changes nothing
    assert reg.aliases["previous"] == "5"


def test_command_writes_the_report_and_exit_codes(tmp_path):
    feats = tmp_path / "features.parquet"
    FEATS.to_parquet(feats)
    report = tmp_path / "promotion.json"
    reg = registry({"candidate": "5", "production": "7"})
    assert pr.main(["--features-path", str(feats), "--report", str(report), "--min-r2", "0.5"],
                   registry=reg) == 0
    saved = json.loads(report.read_text())
    assert saved["action"] == "promote" and saved["promoted"] and "at" in saved
    # the evaluation period is the configured test split of the whole table
    s = CFG["split"]
    expected = pp.time_split(FEATS.sort_values("timestamp"), s["train_frac"], s["val_frac"])[2]
    assert saved["evaluation"]["rows"] == len(expected)
    assert pr.main(["--rollback", "--report", str(report)], registry=reg) == 0
    assert reg.aliases["production"] == "7"
    assert pr.main(["--rollback", "--report", str(report)], registry=registry({})) == 1


def test_a_registry_error_is_not_mistaken_for_a_missing_alias():
    pytest.importorskip("mlflow")
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import PERMISSION_DENIED, RESOURCE_DOES_NOT_EXIST

    class Client:
        def get_model_version_by_alias(self, name, alias):
            raise MlflowException("unauthorized", error_code=PERMISSION_DENIED)

    reg = pr.MlflowRegistry.__new__(pr.MlflowRegistry)
    reg.client, reg.name, reg._error = Client(), "m", MlflowException
    with pytest.raises(MlflowException):
        reg.version_for("production")

    class Missing:
        def get_model_version_by_alias(self, name, alias):
            raise MlflowException("no alias", error_code=RESOURCE_DOES_NOT_EXIST)

    reg.client = Missing()
    assert reg.version_for("production") is None

    from mlflow.exceptions import RestException

    class DagsHubMissing:            # what DagsHub answers for an alias that is not set
        def get_model_version_by_alias(self, name, alias):
            raise RestException({"error_code": "INVALID_PARAMETER_VALUE"})

    reg.client = DagsHubMissing()
    assert reg.version_for("previous") is None


# --- live accuracy -----------------------------------------------------------------

REFERENCE = {"rmse": float(np.sqrt(np.mean((GOOD.predict(TEST[COLS]) - TEST[pp.TARGET]) ** 2))),
             "r2": 0.99}


def test_latest_window_takes_the_newest_hours():
    shuffled = FEATS.sample(frac=1, random_state=0)
    w = perf.latest_window(shuffled, 48)
    assert len(w) == 48 and w["timestamp"].is_monotonic_increasing
    assert w["timestamp"].max() == pd.to_datetime(FEATS["timestamp"], utc=True).max()


def test_accuracy_as_expected_on_new_hours():
    result = perf.check(GOOD, COLS, perf.latest_window(FEATS, 168), REFERENCE)
    assert not result["degraded"] and result["rows"] == 168


def test_changed_demand_is_reported_as_degraded():
    w = perf.latest_window(FEATS, 168)
    w[pp.TARGET] = w[pp.TARGET] * 1.2
    result = perf.check(GOOD, COLS, w, REFERENCE)
    assert result["degraded"] and result["rmse_ratio"] > perf.MAX_RMSE_RATIO
    assert any("test RMSE" in r for r in result["reasons"])


def test_a_quiet_week_with_ordinary_errors_is_not_degraded():
    # demand that hardly varies (a holiday week): the same size of error gives a low R2,
    # which is why R2 is reported but does not decide
    w = perf.latest_window(FEATS, 168)
    rng = np.random.default_rng(0)
    w[pp.TARGET] = 22000 + rng.normal(0, 50, len(w))
    errors = rng.normal(0, 0.9 * REFERENCE["rmse"], len(w))

    class OrdinaryErrors:
        def predict(self, X):
            return w[pp.TARGET].to_numpy() + errors

    result = perf.check(OrdinaryErrors(), COLS, w, REFERENCE)
    assert result["window"]["r2"] < 0.95 and result["rmse_ratio"] < perf.MAX_RMSE_RATIO
    assert not result["degraded"]


def test_performance_command_exit_codes(tmp_path):
    feats, model, metrics = tmp_path / "f.parquet", tmp_path / "m.joblib", tmp_path / "t.json"
    FEATS.to_parquet(feats)
    joblib.dump(GOOD, model)
    metrics.write_text(json.dumps({"features": COLS, "test": REFERENCE}))
    args = ["--features-path", str(feats), "--model-path", str(model), "--metrics-path",
            str(metrics), "--report", str(tmp_path / "r.json")]
    assert perf.main(args) == perf.EXIT_OK
    assert perf.main(args + ["--demand-factor", "1.2"]) == perf.EXIT_DEGRADED
    assert json.loads((tmp_path / "r.json").read_text())["demand_factor"] == 1.2
    metrics.write_text(json.dumps({"features": COLS}))                  # no test metrics
    assert perf.main(args) == perf.EXIT_ERROR


def test_exit_codes_differ_from_the_drift_check():
    from src.monitoring import monitor
    assert {perf.EXIT_OK, perf.EXIT_DEGRADED, perf.EXIT_ERROR} == {0, 98, 1}
    assert perf.EXIT_DEGRADED != monitor.EXIT_DRIFT
