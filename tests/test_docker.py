"""Static checks for the container setup (no Docker needed; CI builds and runs the image).

They catch the usual ways an image breaks or leaks: a dependency missing from the slim
API requirements, pins drifting from requirements.txt, a sample request that no longer
matches the model, secrets or data in the build context, or a container running as root.
"""
import ast
import json
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features import preprocessing as pp
from src.serving import inputs
from src.utils.config import PROJECT_ROOT, load_config

ROOT = Path(PROJECT_ROOT)
DOCKERFILE = (ROOT / "docker" / "Dockerfile.api").read_text()
DOCKERIGNORE = [line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()
                if line.strip() and not line.startswith("#")]


def pins(path):
    out = {}
    for line in (ROOT / path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, version = line.split("==")
            out[name.lower()] = version
    return out


# Python import name -> pip package name, for the packages the API uses
IMPORT_TO_PACKAGE = {"yaml": "pyyaml", "dotenv": "python-dotenv", "sklearn": "scikit-learn",
                     "flask": "flask", "werkzeug": "flask", "pandas": "pandas", "numpy": "numpy",
                     "joblib": "joblib", "xgboost": "xgboost", "lightgbm": "lightgbm",
                     "prometheus_client": "prometheus-client"}
API_MODULES = ["src/serving/app.py", "src/serving/inputs.py", "src/serving/model_loader.py",
               "src/serving/metrics.py",
               "src/features/preprocessing.py", "src/utils/config.py", "src/utils/logger.py"]


def top_level_imports(path):
    """Module-level imports only: imports inside functions (mlflow in model_loader.download)
    run only for the registry command, not in the API."""
    tree = ast.parse((ROOT / path).read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_api_requirements_use_the_same_pins_as_requirements_txt():
    full, api = pins("requirements.txt"), pins("requirements-api.txt")
    assert set(api) <= set(full), set(api) - set(full)
    assert {k: v for k, v in full.items() if k in api} == api


def test_xgboost_is_installed_without_its_cuda_dependency():
    # the same xgboost release as training, minus nvidia-nccl-cu12
    assert "--no-deps" in DOCKERFILE and "grep '^xgboost==' requirements-api.txt" in DOCKERFILE
    assert "import xgboost" in DOCKERFILE  # the build fails if xgboost cannot import


def test_every_api_import_is_installed_in_the_image():
    third_party = set()
    for module in API_MODULES:
        third_party |= {n for n in top_level_imports(module)
                        if n not in sys.stdlib_module_names and n not in ("src", "__future__")}
    unknown = third_party - set(IMPORT_TO_PACKAGE)
    assert not unknown, f"add these to IMPORT_TO_PACKAGE and requirements-api.txt: {unknown}"
    missing = {IMPORT_TO_PACKAGE[n] for n in third_party} - set(pins("requirements-api.txt"))
    assert not missing, missing


def test_image_can_load_every_model_type_training_can_select():
    api = pins("requirements-api.txt")
    for package in ("xgboost", "lightgbm", "scikit-learn"):  # xgboost, lightgbm, random_forest
        assert package in api


def test_build_context_is_an_allow_list_without_secrets_or_data():
    assert DOCKERIGNORE[0] == "*", "the .dockerignore must start by excluding everything"
    allowed = [line[1:] for line in DOCKERIGNORE if line.startswith("!")]
    for path in allowed:
        assert not path.startswith(("data", ".env", ".dvc", ".venv", "tests", "feature_store")), path
    assert "models/model.joblib" in allowed and "reports/train_metrics.json" in allowed


def test_dockerfile_runs_gunicorn_as_non_root_with_a_healthcheck():
    assert re.search(r"^FROM python:3\.12-slim$", DOCKERFILE, re.MULTILINE)
    assert re.search(r"^USER app$", DOCKERFILE, re.MULTILINE)
    assert "HEALTHCHECK" in DOCKERFILE and "/health" in DOCKERFILE
    assert re.search(r"^EXPOSE 8000$", DOCKERFILE, re.MULTILINE)
    assert re.search(r'^CMD \["gunicorn".*create_app\(\)"\]$', DOCKERFILE, re.MULTILINE)
    assert "requirements-api.txt" in DOCKERFILE and "requirements.txt ." not in DOCKERFILE


def test_dockerfile_bakes_in_no_secrets():
    instructions = "\n".join(line for line in DOCKERFILE.upper().splitlines()
                             if not line.lstrip().startswith("#"))
    for word in ("TOKEN", "PASSWORD", "SECRET", "AWS_ACCESS", "EIA_API_KEY", "DAGSHUB"):
        assert word not in instructions, word
    copies = [line for line in instructions.splitlines() if line.startswith("COPY")]
    assert not any(re.search(r"(^|\s)\.ENV\b|\.DVC/", line) for line in copies), copies


def test_gunicorn_does_not_preload_the_model():
    ns = runpy.run_path(str(ROOT / "docker" / "gunicorn.conf.py"))
    assert ns["preload_app"] is False and ns["bind"].endswith(":8000")


def test_gunicorn_heartbeat_files_go_to_a_writable_directory(tmp_path, monkeypatch):
    ns = runpy.run_path(str(ROOT / "docker" / "gunicorn.conf.py"))
    pick = ns["_writable_dir"]
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)                       # like Fargate's root-owned /tmp volume
    open_dir = tmp_path / "open"
    open_dir.mkdir()
    if not os.access(locked, os.W_OK):             # (root can write anywhere; skip that check)
        assert pick(str(locked), str(open_dir)) == str(open_dir)
    assert pick(str(tmp_path / "missing"), str(open_dir)) == str(open_dir)
    assert pick(str(tmp_path / "missing")) is None
    monkeypatch.delenv("GUNICORN_WORKER_TMP_DIR", raising=False)
    # in the image, /dev/shm comes first
    assert '"/dev/shm"' in (ROOT / "docker" / "gunicorn.conf.py").read_text().split("worker_tmp_dir =")[1]


def test_compose_files():
    prod = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    dev = yaml.safe_load((ROOT / "docker-compose.dev.yml").read_text())["services"]
    api = prod["api"]
    assert api["build"]["dockerfile"] == "docker/Dockerfile.api"
    assert all(p.startswith("127.0.0.1:") for p in api["ports"])  # not exposed to the network
    assert api["read_only"] is True and "/tmp" in api["tmpfs"]
    assert prod["mlflow"]["profiles"] == ["tracking"]  # optional service
    assert "--debug" in dev["api"]["command"] and dev["api"]["read_only"] is False
    assert all(v.endswith(":ro") for v in dev["api"]["volumes"])


def synthetic_feature_columns():
    ts = pd.date_range("2024-01-01", periods=24 * 10, freq="h")
    raw = pd.DataFrame({"timestamp": ts, pp.TARGET: 20000 + np.arange(len(ts), dtype=float)})
    for col in pp.WEATHER_COLS:
        raw[col] = 10.0
    return pp.get_feature_columns(pp.build_features(raw, load_config()))


def test_sample_request_matches_the_features_and_passes_validation():
    body = json.loads((ROOT / "docker" / "sample_request.json").read_text())
    features = synthetic_feature_columns()
    assert set(body["instances"][0]) == set(features)
    X = inputs.parse_instances(body["instances"], features)
    assert X.shape == (1, len(features))


METRICS = ROOT / "reports" / "train_metrics.json"


@pytest.mark.skipif(not METRICS.exists(), reason="run dvc pull")
def test_sample_request_matches_the_trained_model():
    body = json.loads((ROOT / "docker" / "sample_request.json").read_text())
    assert set(body["instances"][0]) == set(json.loads(METRICS.read_text())["features"])
