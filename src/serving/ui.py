"""A small browser page for the prediction API, served at GET /.

The page is a client of the API, nothing more: it calls /health, /model-info and
/predict from the browser, exactly as any other client would, so it adds no new way
into the model. The user edits the inputs a person understands (hour, weekday,
month, weather, recent demand); the page derives the rest the same way
build_features() does (cyclical encodings, weekend flag, heating and cooling
degrees) and shows the JSON it sends. The 24 h and 168 h rolling statistics are
prefilled from the sample request and can be changed under "More inputs".

The page holds no data and needs no key; when API_KEY is set, the key typed into
the page is sent as the X-API-Key header of its /predict and /model-info calls and
is never stored. Values are written to the page with textContent only, and the
response carries a Content-Security-Policy that allows no outside sources.
"""
from __future__ import annotations

import json

# docker/sample_request.json, row 0 (tests/test_ui.py checks they stay the same)
SAMPLE = {
    "temperature_c": 12.3, "humidity_pct": 73, "wind_speed_kmh": 40.2, "cloud_cover_pct": 100,
    "solar_radiation_wm2": 73.0, "hour": 16, "day_of_week": 5, "month": 1, "is_weekend": 1,
    "is_holiday": 0, "hour_sin": -0.866025, "hour_cos": -0.5, "dow_sin": -0.974928,
    "dow_cos": -0.222521, "month_sin": 0.0, "month_cos": 1.0,
    "demand_lag_1": 21764.0, "demand_lag_2": 21896.0, "demand_lag_3": 22013.0,
    "demand_lag_24": 23297.0, "demand_lag_48": 25477.0, "demand_lag_168": 24007.0,
    "demand_roll_mean_24": 23378.083333, "demand_roll_std_24": 1976.431455,
    "demand_roll_mean_168": 24032.488095, "demand_roll_std_168": 2450.014056,
    "heating_degrees": 5.7, "cooling_degrees": 0.0,
}

CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GridPulse forecast</title>
<style>
  :root { --ink:#1b2430; --muted:#5d6b7a; --line:#dde3ea; --bg:#f5f7fa; --card:#fff;
          --accent:#0b6bcb; --ok:#1e8e3e; --bad:#c5221f; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
         color:var(--ink); background:var(--bg); }
  header { background:var(--card); border-bottom:1px solid var(--line); padding:14px 24px;
           display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  header h1 { font-size:19px; margin:0; }
  header .sub { color:var(--muted); font-size:13px; }
  .pill { margin-left:auto; padding:4px 12px; border-radius:999px; font-size:13px;
          font-weight:600; background:#eef1f5; color:var(--muted); }
  .pill.ok { background:#e6f4ea; color:var(--ok); } .pill.bad { background:#fce8e6; color:var(--bad); }
  main { max-width:1100px; margin:20px auto; padding:0 16px; display:grid;
         grid-template-columns:1.35fr 1fr; gap:16px; }
  @media (max-width:860px) { main { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; }
  h2 { font-size:15px; margin:0 0 12px; }
  fieldset { border:0; padding:0; margin:0 0 14px; }
  legend { font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.04em;
           color:var(--muted); margin-bottom:6px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; }
  label { display:flex; flex-direction:column; font-size:13px; color:var(--muted); gap:3px; }
  label.check { flex-direction:row; align-items:center; gap:8px; color:var(--ink); padding-top:18px; }
  input, select { font:inherit; color:var(--ink); padding:7px 9px; border:1px solid var(--line);
                  border-radius:6px; background:#fff; width:100%; }
  input[type=checkbox] { width:auto; }
  details { margin:4px 0 14px; } summary { cursor:pointer; color:var(--accent); font-size:13px; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  button { font:inherit; font-weight:600; border:0; border-radius:6px; padding:10px 18px;
           cursor:pointer; background:var(--accent); color:#fff; }
  button.secondary { background:#eef1f5; color:var(--ink); }
  button:disabled { opacity:.6; cursor:wait; }
  .result { text-align:center; padding:18px 8px 6px; }
  .big { font-size:44px; font-weight:700; letter-spacing:-.02em; }
  .unit { font-size:18px; color:var(--muted); font-weight:600; }
  .delta { color:var(--muted); margin-top:4px; }
  .error { color:var(--bad); white-space:pre-wrap; text-align:left; }
  dl { display:grid; grid-template-columns:auto 1fr; gap:6px 14px; margin:0; font-size:14px; }
  dt { color:var(--muted); } dd { margin:0; word-break:break-all; }
  pre { background:#f0f3f7; border-radius:6px; padding:10px; font-size:12px; overflow:auto;
        max-height:260px; margin:8px 0 0; }
  .muted { color:var(--muted); font-size:13px; }
</style>
</head>
<body>
<header>
  <h1>GridPulse</h1>
  <span class="sub">Hourly electricity demand forecast, California (CISO)</span>
  <span id="status" class="pill">Checking API...</span>
</header>
<main>
  <section class="card">
    <h2>Inputs for the hour to forecast</h2>
    <form id="form" autocomplete="off">
      <fieldset><legend>When</legend><div class="grid">
        <label>Hour of day (0-23)<input id="hour" type="number" min="0" max="23" step="1"></label>
        <label>Day of week<select id="day_of_week">
          <option value="0">Monday</option><option value="1">Tuesday</option>
          <option value="2">Wednesday</option><option value="3">Thursday</option>
          <option value="4">Friday</option><option value="5">Saturday</option>
          <option value="6">Sunday</option></select></label>
        <label>Month<select id="month"></select></label>
        <label class="check"><input id="is_holiday" type="checkbox"> Public holiday</label>
      </div></fieldset>
      <fieldset><legend>Weather</legend><div class="grid">
        <label>Temperature (&deg;C)<input id="temperature_c" type="number" step="0.1" min="-40" max="60"></label>
        <label>Humidity (%)<input id="humidity_pct" type="number" step="1" min="0" max="100"></label>
        <label>Wind (km/h)<input id="wind_speed_kmh" type="number" step="0.1" min="0" max="250"></label>
        <label>Cloud cover (%)<input id="cloud_cover_pct" type="number" step="1" min="0" max="100"></label>
        <label>Solar radiation (W/m&sup2;)<input id="solar_radiation_wm2" type="number" step="1" min="0"></label>
      </div></fieldset>
      <fieldset><legend>Recent demand (MWh)</legend><div class="grid">
        <label>1 hour ago<input id="demand_lag_1" type="number" step="1"></label>
        <label>2 hours ago<input id="demand_lag_2" type="number" step="1"></label>
        <label>3 hours ago<input id="demand_lag_3" type="number" step="1"></label>
        <label>1 day ago<input id="demand_lag_24" type="number" step="1"></label>
        <label>2 days ago<input id="demand_lag_48" type="number" step="1"></label>
        <label>1 week ago<input id="demand_lag_168" type="number" step="1"></label>
      </div></fieldset>
      <details><summary>More inputs: rolling averages of past demand</summary><div class="grid" style="margin-top:10px">
        <label>Mean, last 24 h<input id="demand_roll_mean_24" type="number" step="any"></label>
        <label>Std dev, last 24 h<input id="demand_roll_std_24" type="number" step="any"></label>
        <label>Mean, last week<input id="demand_roll_mean_168" type="number" step="any"></label>
        <label>Std dev, last week<input id="demand_roll_std_168" type="number" step="any"></label>
      </div></details>
      <div class="row">
        <button id="go" type="submit">Forecast demand</button>
        <button id="reset" type="button" class="secondary">Load sample hour</button>
        <label style="flex:1;min-width:180px">API key (only when the API requires one)
          <input id="key" type="password" placeholder="X-API-Key"></label>
      </div>
    </form>
  </section>
  <div style="display:grid;gap:16px;align-content:start">
    <section class="card">
      <h2>Forecast</h2>
      <div id="result" class="result muted">Press "Forecast demand".</div>
    </section>
    <section class="card">
      <h2>Model</h2>
      <dl id="model"><dt>Status</dt><dd>loading...</dd></dl>
    </section>
    <section class="card">
      <h2>Request sent to POST /predict</h2>
      <pre id="request">-</pre>
    </section>
  </div>
</main>
<script>
const SAMPLE = __SAMPLE__;
const BASE_TEMP = __BASE_TEMP__;
const EDITABLE = ["hour","day_of_week","month","temperature_c","humidity_pct","wind_speed_kmh",
  "cloud_cover_pct","solar_radiation_wm2","demand_lag_1","demand_lag_2","demand_lag_3",
  "demand_lag_24","demand_lag_48","demand_lag_168","demand_roll_mean_24","demand_roll_std_24",
  "demand_roll_mean_168","demand_roll_std_168"];
const $ = (id) => document.getElementById(id);
const MONTHS = ["January","February","March","April","May","June","July","August",
  "September","October","November","December"];
MONTHS.forEach((m, i) => { const o = document.createElement("option");
  o.value = String(i + 1); o.textContent = m; $("month").appendChild(o); });
const r6 = (x) => Math.round(x * 1e6) / 1e6;

function loadSample() {
  EDITABLE.forEach((k) => { $(k).value = SAMPLE[k]; });
  $("is_holiday").checked = SAMPLE.is_holiday === 1;
}

// the same derived features as build_features() in src/features/preprocessing.py
function buildRow() {
  const row = {};
  for (const k of EDITABLE) {
    const v = $(k).value.trim();
    if (v === "") throw new Error("Please fill in: " + $(k).closest("label").firstChild.textContent.trim());
    row[k] = Number(v);
  }
  const h = row.hour, d = row.day_of_week, m = row.month, t = row.temperature_c;
  row.is_weekend = d >= 5 ? 1 : 0;
  row.is_holiday = $("is_holiday").checked ? 1 : 0;
  row.hour_sin = r6(Math.sin(2 * Math.PI * h / 24));  row.hour_cos = r6(Math.cos(2 * Math.PI * h / 24));
  row.dow_sin = r6(Math.sin(2 * Math.PI * d / 7));    row.dow_cos = r6(Math.cos(2 * Math.PI * d / 7));
  row.month_sin = r6(Math.sin(2 * Math.PI * (m - 1) / 12));
  row.month_cos = r6(Math.cos(2 * Math.PI * (m - 1) / 12));
  row.heating_degrees = r6(Math.max(BASE_TEMP - t, 0));
  row.cooling_degrees = r6(Math.max(t - BASE_TEMP, 0));
  const ordered = {};
  Object.keys(SAMPLE).forEach((k) => { ordered[k] = row[k]; });
  return ordered;
}

function headers(json) {
  const h = {}; const key = $("key").value.trim();
  if (json) h["Content-Type"] = "application/json";
  if (key) h["X-API-Key"] = key;
  return h;
}

function setModel(pairs) {
  const dl = $("model"); dl.replaceChildren();
  for (const [k, v] of pairs) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    dl.append(dt, dd);
  }
}

async function refreshStatus() {
  const pill = $("status");
  try {
    const r = await fetch("health"); const b = await r.json();
    pill.className = "pill " + (r.ok ? "ok" : "bad");
    pill.textContent = r.ok ? "API up, model loaded" : "API up, no model";
  } catch (e) { pill.className = "pill bad"; pill.textContent = "API unreachable"; }
  try {
    const r = await fetch("model-info", { headers: headers(false) });
    if (r.status === 401) { setModel([["Status", "Enter the API key to see the model details"]]); return; }
    const m = await r.json();
    if (!r.ok) { setModel([["Status", m.message || r.statusText]]); return; }
    const t = m.test_metrics || {};
    const pairs = [["Version", m.model_version], ["Algorithm", m.algorithm],
                   ["Features", String(m.n_features ?? (m.features || []).length)]];
    if (m.registry_alias) pairs.push(["Registry alias", m.registry_alias]);
    if (t.r2 != null) pairs.push(["Test R²", Number(t.r2).toFixed(4)]);
    if (t.mape != null) pairs.push(["Test MAPE", (Number(t.mape) * (t.mape < 1 ? 100 : 1)).toFixed(2) + " %"]);
    if (t.rmse != null) pairs.push(["Test RMSE", Number(t.rmse).toFixed(1) + " MWh"]);
    if (m.sha256) pairs.push(["File SHA-256", m.sha256.slice(0, 16) + "..."]);
    setModel(pairs);
  } catch (e) { setModel([["Status", "could not read /model-info"]]); }
}

function showError(text) {
  const box = $("result"); box.replaceChildren();
  const p = document.createElement("div"); p.className = "error"; p.textContent = text; box.append(p);
}

$("form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  let row;
  try { row = buildRow(); } catch (e) { showError(e.message); return; }
  const body = { instances: [row] };
  $("request").textContent = JSON.stringify(body, null, 2);
  const btn = $("go"); btn.disabled = true;
  const t0 = performance.now();
  try {
    const r = await fetch("predict", { method: "POST", headers: headers(true), body: JSON.stringify(body) });
    const ms = Math.round(performance.now() - t0);
    const b = await r.json();
    if (!r.ok) {
      showError("HTTP " + r.status + ": " + (b.message || b.error || "error") +
                (b.details ? "\n- " + b.details.join("\n- ") : ""));
      return;
    }
    const mwh = b.predictions[0].demand_mwh;
    const box = $("result"); box.className = "result"; box.replaceChildren();
    const big = document.createElement("div"); big.className = "big";
    big.textContent = Math.round(mwh).toLocaleString("en-US") + " ";
    const unit = document.createElement("span"); unit.className = "unit"; unit.textContent = "MWh";
    big.append(unit);
    const diff = mwh - row.demand_lag_1;
    const delta = document.createElement("div"); delta.className = "delta";
    delta.textContent = (diff >= 0 ? "+" : "−") + Math.abs(Math.round(diff)).toLocaleString("en-US") +
      " MWh compared with the hour before";
    const meta = document.createElement("div"); meta.className = "muted"; meta.style.marginTop = "8px";
    meta.textContent = "Model " + b.model_version + " · answered in " + ms + " ms";
    box.append(big, delta, meta);
  } catch (e) { showError("Request failed: " + e.message); }
  finally { btn.disabled = false; }
});

$("reset").addEventListener("click", loadSample);
$("key").addEventListener("change", refreshStatus);
loadSample();
refreshStatus();
</script>
</body>
</html>
"""


def render(base_temp_c: float) -> str:
    """The page, with the sample hour and the heating/cooling base temperature filled in."""
    return (_PAGE.replace("__SAMPLE__", json.dumps(SAMPLE))
                 .replace("__BASE_TEMP__", json.dumps(float(base_temp_c))))
