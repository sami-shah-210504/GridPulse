"""Send demonstration traffic to the API, so the Grafana dashboard and the alerts have
something to show (Step 14).

    python -m src.monitoring.traffic --minutes 5                     # valid requests, about 5 per second
    python -m src.monitoring.traffic --minutes 4 --bad-share 0.5     # half invalid: GridPulseManyRejectedRequests fires
    python -m src.monitoring.traffic --minutes 5 --demand-factor 0.8 # lower recent demand: predictions move down

Each request is the sample feature row in docker/sample_request.json with a little
random noise, so the predicted values spread out. Invalid requests leave out features or
send an impossible temperature, and are answered with 422. If API_KEY is set, it is sent
as X-API-Key. For local and test deployments only; no real customer data is involved.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from src.utils.config import PROJECT_ROOT

SAMPLE = Path(PROJECT_ROOT) / "docker" / "sample_request.json"
DEMAND_PREFIX = "demand_"


def make_row(base: dict, rng: random.Random, demand_factor: float) -> dict:
    row = dict(base)
    for col, value in base.items():
        if col.startswith(DEMAND_PREFIX):
            jitter = 1.0 if "_std_" in col else rng.uniform(0.95, 1.05)
            row[col] = round(value * demand_factor * jitter, 3)
    row["temperature_c"] = round(base["temperature_c"] + rng.uniform(-3, 3), 2)
    return row


def bad_body(base: dict, rng: random.Random) -> dict:
    if rng.random() < 0.5:
        return {"instances": [{"temperature_c": base["temperature_c"]}]}   # missing features
    row = dict(base)
    row["temperature_c"] = 500.0                                          # outside the valid range
    return {"instances": [row]}


def send(url: str, body: dict, api_key: str | None, timeout: float = 5.0) -> int:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return 0     # no answer: counted as "no response"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--rate", type=float, default=5.0, help="requests per second")
    ap.add_argument("--bad-share", type=float, default=0.0, help="share of invalid requests, 0 to 1")
    ap.add_argument("--demand-factor", type=float, default=1.0,
                    help="multiply the recent-demand features (lags, rolling means)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not 0 <= args.bad_share <= 1 or args.rate <= 0 or args.minutes <= 0:
        ap.error("--bad-share must be 0 to 1, --rate and --minutes positive")

    base = json.loads(SAMPLE.read_text())["instances"][0]
    rng = random.Random(args.seed)
    api_key = os.environ.get("API_KEY") or None
    url = args.url.rstrip("/") + "/predict"
    end = time.monotonic() + args.minutes * 60
    counts: Counter = Counter()
    next_report = time.monotonic() + 10
    print(f"Sending to {url} for {args.minutes:g} min at {args.rate:g}/s "
          f"(invalid share {args.bad_share:g}, demand factor {args.demand_factor:g})")
    while time.monotonic() < end:
        started = time.monotonic()
        if rng.random() < args.bad_share:
            body = bad_body(base, rng)
        else:
            body = {"instances": [make_row(base, rng, args.demand_factor)]}
        counts[send(url, body, api_key)] += 1
        if time.monotonic() >= next_report:
            print("  " + ", ".join(f"{k or 'no response'}: {v}" for k, v in sorted(counts.items())),
                  flush=True)
            next_report += 10
        time.sleep(max(0.0, 1 / args.rate - (time.monotonic() - started)))
    print("Done: " + ", ".join(f"{k or 'no response'}: {v}" for k, v in sorted(counts.items())))
    return 0 if counts.get(200) else 1


if __name__ == "__main__":
    sys.exit(main())
