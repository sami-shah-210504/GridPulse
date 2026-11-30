"""BentoML service tests. The shared prediction logic and the container setup are tested
everywhere; the service itself only where BentoML is installed (.venv-bento, see
docs/bentoml.md), where it must give exactly the Flask API's answers.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import yaml
from sklearn.linear_model import Ridge

from src.features import preprocessing as pp
from src.serving import inputs, model_loader, predictor
from src.utils.config import PROJECT_ROOT, load_config

ROOT = Path(PROJECT_ROOT)
CFG = load_config()
SAMPLE = json.loads((ROOT / "docker" / "sample_request.json").read_text())


@pytest.fixture(scope="module")
def model_files(tmp_path_factory):
    from tests.test_api import make_raw
    feats = pp.build_features(make_raw(), CFG)
    cols = pp.get_feature_columns(feats)
    d = tmp_path_factory.mktemp("bento_model")
    joblib.dump(Ridge().fit(feats[cols], feats[pp.TARGET]), d / "model.joblib")
    (d / "train_metrics.json").write_text(json.dumps({"selected": "ridge", "features": cols}))
    return d


@pytest.fixture()
def loaded(model_files):
    return model_loader.load(model_files / "model.joblib", model_files / "train_metrics.json",
                             model_files / "absent.json")


# --- the shared prediction logic (Flask and BentoML both call it) ------------------

@pytest.mark.parametrize("body", [[], "x", {}, {"instances": [], "next": {}},
                                  {"history": []}, {"instances": [{}], "extra": 1}])
def test_bad_shapes_are_400(loaded, body):
    with pytest.raises(inputs.RequestError) as err:
        predictor.predict(body, loaded, CFG)
    assert err.value.status == 400


def test_missing_features_are_422_and_named(loaded):
    with pytest.raises(inputs.RequestError) as err:
        predictor.predict({"instances": [{"hour": 1}]}, loaded, CFG)
    assert err.value.status == 422 and any("temperature_c" in d for d in err.value.details)


def test_valid_request_returns_one_rounded_value_per_row(loaded):
    payload, values = predictor.predict(SAMPLE, loaded, CFG)
    assert payload["n"] == 1 and payload["model_version"] == loaded.version
    assert payload["predictions"][0]["demand_mwh"] == round(float(values[0]), 1)


def test_invalid_model_output_is_refused(loaded):
    broken = SimpleNamespace(features=loaded.features, version="x",
                             predict=lambda X: np.full(len(X), np.nan))
    with pytest.raises(predictor.InvalidOutput):
        predictor.predict(SAMPLE, broken, CFG)


# --- container and environment ---------------------------------------------------

def test_bento_image_reuses_the_api_image_layers():
    api = (ROOT / "docker" / "Dockerfile.api").read_text()
    bento = (ROOT / "docker" / "Dockerfile.bento").read_text()
    start = api.index("FROM python:3.12-slim")
    end = api.index(" && rm /tmp/requirements-no-xgb.txt\n") + len(" && rm /tmp/requirements-no-xgb.txt\n")
    shared = api[start:end]
    # byte-identical instructions up to the dependency install = Docker's layer cache hits
    assert shared in bento and bento.index(shared) == bento.index("FROM ")


def test_bento_image_is_non_root_read_only_and_health_checked():
    bento = (ROOT / "docker" / "Dockerfile.bento").read_text()
    assert re.search(r"^USER app$", bento, re.MULTILINE) and "/readyz" in bento
    assert "src.serving.bento_service:GridPulse" in bento and "BENTOML_HOME=/tmp/bentoml" in bento
    svc = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["bento"]
    assert svc["profiles"] == ["bento"] and svc["read_only"] is True and "/tmp" in svc["tmpfs"]
    assert svc["ports"] == ["127.0.0.1:3001:3000"]
    assert "!requirements-bento.txt" in (ROOT / ".dockerignore").read_text()


def test_bentoml_is_pinned_to_one_version():
    lines = [ln.strip() for ln in (ROOT / "requirements-bento.txt").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    assert len(lines) == 1 and re.fullmatch(r"bentoml==\d+\.\d+\.\d+", lines[0]), lines
    assert "bentoml" not in (ROOT / "requirements.txt").read_text()


# --- the service itself (only where BentoML is installed) -------------------------

class Ctx:
    def __init__(self, key=None):
        self.request = SimpleNamespace(headers={"x-api-key": key} if key else {})


def service(model_files, monkeypatch, api_key=None):
    bento = pytest.importorskip("src.serving.bento_service", exc_type=ImportError)
    monkeypatch.setenv("MODEL_PATH", str(model_files / "model.joblib"))
    monkeypatch.setenv("METRICS_PATH", str(model_files / "train_metrics.json"))
    monkeypatch.setenv("MODEL_META_PATH", str(model_files / "absent.json"))
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    if api_key:
        monkeypatch.setenv("API_KEY", api_key)
    else:
        monkeypatch.delenv("API_KEY", raising=False)
    cls = getattr(bento.GridPulse, "inner", bento.GridPulse)
    return bento, cls()


def call(svc, name, **kwargs):
    method = type(svc).__dict__[name]
    return getattr(method, "func", method)(svc, **kwargs)


def test_bento_and_flask_give_the_same_answer(model_files, monkeypatch):
    _, svc = service(model_files, monkeypatch)
    from src.serving.app import create_app
    flask = create_app(model=svc.model, config=CFG).test_client()
    bento_out = call(svc, "predict", ctx=Ctx(), **SAMPLE)
    assert bento_out == flask.post("/predict", json=SAMPLE).get_json()
    assert call(svc, "model_info", ctx=Ctx())["n_features"] == len(svc.model.features)


def test_bento_maps_input_errors_to_the_same_status(model_files, monkeypatch):
    bento, svc = service(model_files, monkeypatch)
    with pytest.raises(bento.RequestRejected) as err:
        call(svc, "predict", ctx=Ctx(), instances=[{"hour": 1}])
    assert err.value.error_code == 422 and err.value.details
    with pytest.raises(bento.RequestRejected) as err:
        call(svc, "predict", ctx=Ctx(), instances=[], next={})
    assert err.value.error_code == 400


def test_bento_checks_the_api_key(model_files, monkeypatch):
    bento, svc = service(model_files, monkeypatch, api_key="k1, k2")
    for ctx in (Ctx(), Ctx("wrong")):
        with pytest.raises(bento.RequestRejected) as err:
            call(svc, "predict", ctx=ctx, **SAMPLE)
        assert err.value.error_code == 401
    assert call(svc, "predict", ctx=Ctx("k2"), **SAMPLE)["n"] == 1
