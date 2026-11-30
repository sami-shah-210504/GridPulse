#!/usr/bin/env bash
# Smoke test for the BentoML service: readiness, model info, one valid and two invalid
# predictions, BentoML's own metrics, and, if the Flask API is also running, the same
# prediction from both. Usage: docker/smoke_test_bento.sh [bento_url] [flask_url]
# (defaults http://localhost:3001 and http://localhost:8000). API_KEY is sent if set.
set -euo pipefail
BASE="${1:-http://localhost:3001}"
FLASK="${2:-http://localhost:8000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
fail() { echo "BENTO SMOKE TEST FAILED: $*" >&2; exit 1; }
AUTH=()
if [ -n "${API_KEY:-}" ]; then AUTH=(-H "X-API-Key: $API_KEY"); fi
JSON=(-H 'Content-Type: application/json')

echo "Waiting for $BASE/readyz ..."
for i in $(seq 1 45); do
  if curl -fsS "$BASE/readyz" >/dev/null 2>&1; then break; fi
  [ "$i" = 45 ] && fail "/readyz did not return 200 within 90 s"
  sleep 2
done

echo "--- POST /model_info"
info=$(curl -fsS "${AUTH[@]}" "${JSON[@]}" -X POST "$BASE/model_info" -d '{}')
python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print({k: d[k] for k in ("model_version","algorithm","n_features","sha256")}); assert d["n_features"] == 28' "$info" \
  || fail "/model_info"

echo "--- POST /predict (valid)"
resp=$(curl -fsS "${AUTH[@]}" "${JSON[@]}" -X POST "$BASE/predict" -d @"$HERE/sample_request.json")
echo "$resp"
python3 -c 'import json,sys; p=json.loads(sys.argv[1])["predictions"][0]["demand_mwh"]; assert 15000 < p < 30000, p' "$resp" \
  || fail "prediction outside the plausible range 15,000 to 30,000 MWh"

echo "--- POST /predict (missing features, expect 422)"
code=$(curl -s -o /tmp/bento_422.json -w '%{http_code}' "${AUTH[@]}" "${JSON[@]}" -X POST "$BASE/predict" -d '{"instances":[{"temperature_c":12.3}]}')
echo "$code $(head -c 200 /tmp/bento_422.json)"; [ "$code" = 422 ] || fail "expected 422, got $code"

echo "--- POST /predict (both shapes at once, expect 400)"
code=$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" "${JSON[@]}" -X POST "$BASE/predict" -d '{"instances":[],"next":{}}')
echo "$code"; [ "$code" = 400 ] || fail "expected 400, got $code"

if [ -n "${API_KEY:-}" ]; then
  echo "--- POST /predict (no API key, expect 401)"
  code=$(curl -s -o /dev/null -w '%{http_code}' "${JSON[@]}" -X POST "$BASE/predict" -d @"$HERE/sample_request.json")
  echo "$code"; [ "$code" = 401 ] || fail "expected 401 without the API key, got $code"
fi

echo "--- GET /metrics (BentoML's own)"
curl -fsS "$BASE/metrics" | grep -c '^bentoml_' || fail "no bentoml_ metrics"

if curl -fsS "$FLASK/health" >/dev/null 2>&1; then
  echo "--- the same request to Flask ($FLASK)"
  other=$(curl -fsS "${AUTH[@]}" "${JSON[@]}" -X POST "$FLASK/predict" -d @"$HERE/sample_request.json")
  echo "$other"
  python3 -c 'import json,sys; a,b=(json.loads(x)["predictions"] for x in sys.argv[1:]); assert a == b, (a, b); print("identical predictions")' "$resp" "$other" \
    || fail "BentoML and Flask disagree"
fi

echo "BENTO SMOKE TEST PASSED"
