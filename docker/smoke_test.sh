#!/usr/bin/env bash
# Smoke test for a running API container: health, metadata, one valid and two
# invalid predictions, and the Prometheus metrics that count them.
# Usage: docker/smoke_test.sh [base_url]   (default http://localhost:8000)
# If API_KEY is set in the environment, it is sent as X-API-Key, and a request
# without the key must be refused with 401.
# The sample is the feature row for 2023-01-08 00:00 UTC; actual demand was 22,131 MWh.
set -euo pipefail
BASE="${1:-http://localhost:8000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
fail() { echo "SMOKE TEST FAILED: $*" >&2; exit 1; }
AUTH=()
if [ -n "${API_KEY:-}" ]; then AUTH=(-H "X-API-Key: $API_KEY"); fi

echo "Waiting for $BASE/health ..."
for i in $(seq 1 30); do
  if curl -fsS "$BASE/health" >/dev/null 2>&1; then break; fi
  [ "$i" = 30 ] && fail "/health did not return 200 within 60 s"
  sleep 2
done

echo "--- GET /health";      curl -fsS "$BASE/health"; echo
echo "--- GET /model-info"
info=$(curl -fsS "${AUTH[@]}" "$BASE/model-info")
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print({k: d[k] for k in ("model_version","algorithm","n_features","sha256")}); assert d["n_features"] == 28, "expected 28 features"' "$info" \
  || fail "/model-info"

echo "--- POST /predict (valid)"
resp=$(curl -fsS "${AUTH[@]}" -X POST "$BASE/predict" -H 'Content-Type: application/json' -d @"$HERE/sample_request.json")
echo "$resp"
python3 -c 'import json,sys; p=json.loads(sys.argv[1])["predictions"][0]["demand_mwh"]; assert 15000 < p < 30000, p' "$resp" \
  || fail "prediction outside the plausible range 15,000 to 30,000 MWh"

echo "--- POST /predict (not JSON, expect 415)"
code=$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" -X POST "$BASE/predict" -d 'x')
echo "$code"; [ "$code" = 415 ] || fail "expected 415, got $code"

echo "--- POST /predict (missing features, expect 422)"
code=$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" -X POST "$BASE/predict" -H 'Content-Type: application/json' -d '{"instances":[{"temperature_c":12.3}]}')
echo "$code"; [ "$code" = 422 ] || fail "expected 422, got $code"

echo "--- GET /metrics (the requests above are counted, across all workers)"
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/metrics")
if [ "$code" = 404 ]; then
  echo "skipped: this image predates /metrics (a rollback to an older tag)"
else
metrics=$(curl -fsS "$BASE/metrics") || fail "/metrics returned $code"
echo "$metrics" | grep -E '^gridpulse_(predictions_total|model_loaded|model_info)' || true
python3 -c '
import re, sys
t = sys.argv[1]
m = re.search(r"^gridpulse_predictions_total (\S+)$", t, re.M)
assert m and float(m.group(1)) >= 1, "no predictions counted"
assert re.search(r"^gridpulse_http_requests_total\{[^}]*status=\"422\"[^}]*\} ", t, re.M), "the 422 response was not counted"
' "$metrics" || fail "/metrics"
fi

if [ -n "${API_KEY:-}" ]; then
  echo "--- POST /predict (no API key, expect 401)"
  code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/predict" -H 'Content-Type: application/json' -d @"$HERE/sample_request.json")
  echo "$code"; [ "$code" = 401 ] || fail "expected 401 without the API key, got $code"
fi

echo "SMOKE TEST PASSED"
