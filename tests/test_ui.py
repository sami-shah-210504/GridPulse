"""The browser page at GET /: served, safe, and consistent with the API and the features."""
import json
import math

import pytest

from src.features import preprocessing as pp
from src.serving import ui
from src.utils.config import PROJECT_ROOT, load_config
from tests.test_api import (  # noqa: F401
    CFG,
    FEATURE_COLS,
    artifacts,
    client,
    keyed_client,
)

CONFIG = load_config()


def test_page_is_served_as_html(client):  # noqa: F811
    r = client.get("/")
    assert r.status_code == 200
    assert r.content_type.startswith("text/html")
    text = r.get_data(as_text=True)
    assert "<title>GridPulse forecast</title>" in text
    assert "__SAMPLE__" not in text and "__BASE_TEMP__" not in text


def test_page_has_a_strict_content_security_policy(client):  # noqa: F811
    r = client.get("/")
    csp = r.headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "connect-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    # no outside scripts, styles or fonts: the page works without internet access
    text = r.get_data(as_text=True)
    assert "http://" not in text and "https://" not in text


def test_page_stays_open_but_the_api_behind_it_does_not(keyed_client):  # noqa: F811
    assert keyed_client.get("/").status_code == 200
    assert keyed_client.post("/predict", json={"instances": [ui.SAMPLE]}).status_code == 401


def test_page_writes_values_with_text_content_only():
    # the page never inserts server answers as HTML
    assert "innerHTML" not in ui._PAGE and "document.write" not in ui._PAGE


def test_sample_matches_the_sample_request_file():
    body = json.loads((PROJECT_ROOT / "docker" / "sample_request.json").read_text())
    assert ui.SAMPLE == body["instances"][0]


def test_sample_has_exactly_the_model_features():
    assert set(ui.SAMPLE) == set(FEATURE_COLS)


def test_sample_hour_is_accepted_by_the_api(client):  # noqa: F811
    r = client.post("/predict", json={"instances": [ui.SAMPLE]})
    assert r.status_code == 200
    assert r.get_json()["predictions"][0]["demand_mwh"] > 0


def test_derived_features_in_the_page_follow_build_features():
    # the sample was taken from build_features(); the page's formulas must give the same values
    s = ui.SAMPLE
    base = CONFIG["features"]["base_temp_c"]
    expected = {
        "hour_sin": math.sin(2 * math.pi * s["hour"] / 24),
        "hour_cos": math.cos(2 * math.pi * s["hour"] / 24),
        "dow_sin": math.sin(2 * math.pi * s["day_of_week"] / 7),
        "dow_cos": math.cos(2 * math.pi * s["day_of_week"] / 7),
        "month_sin": math.sin(2 * math.pi * (s["month"] - 1) / 12),
        "month_cos": math.cos(2 * math.pi * (s["month"] - 1) / 12),
        "heating_degrees": max(base - s["temperature_c"], 0),
        "cooling_degrees": max(s["temperature_c"] - base, 0),
        "is_weekend": int(s["day_of_week"] >= 5),
    }
    for name, value in expected.items():
        assert s[name] == pytest.approx(value, abs=1e-5), name
    # and the page uses exactly those formulas
    for js in ("Math.sin(2 * Math.PI * h / 24)", "Math.sin(2 * Math.PI * d / 7)",
               "Math.sin(2 * Math.PI * (m - 1) / 12)", "Math.max(BASE_TEMP - t, 0)",
               "d >= 5 ? 1 : 0"):
        assert js in ui._PAGE, js


def test_page_uses_the_configured_base_temperature(client):  # noqa: F811
    text = client.get("/").get_data(as_text=True)
    assert f"const BASE_TEMP = {float(CFG['features']['base_temp_c'])};" in text


def test_feature_definitions_are_still_the_ones_the_page_copies():
    # if build_features() changes these, the page must change too
    import inspect
    src = inspect.getsource(pp)
    for line in ('np.sin(2 * np.pi * local.hour / 24)', 'np.sin(2 * np.pi * local.dayofweek / 7)',
                 'np.sin(2 * np.pi * (local.month - 1) / 12)', '(local.dayofweek >= 5)',
                 '(base_temp_c - df["temperature_c"]).clip(lower=0)'):
        assert line in src, line
