"""Input-drift monitoring: compare recent data against the training reference.

The drift DECISION is computed here (PSI + KS test per feature) so it does not
depend on Evidently's output format. Evidently is used to produce the HTML
report as human-readable evidence, and is optional at run time.

Exit code: 0 = no drift, 1 = drift detected (Airflow can branch on it).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger("gridpulse.monitoring")

# Calendar features are deterministic and trend with the season, so they are
# excluded. Weather and recent demand level are what can really shift.
MONITORED = [
    "temperature_c", "humidity_pct", "wind_speed_kmh", "cloud_cover_pct",
    "solar_radiation_wm2", "demand_lag_1", "demand_roll_mean_24",
]
PSI_THRESHOLD = 0.2          # common rule: >= 0.2 is a significant shift
DRIFT_SHARE_THRESHOLD = 0.3  # dataset drift if >= 30% of monitored features drift
MIN_CURRENT_ROWS = 100


def psi(reference, current, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant in the reference
        return 0.0 if np.allclose(np.unique(cur), edges[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame,
                 features: list[str] | None = None,
                 psi_threshold: float = PSI_THRESHOLD,
                 share_threshold: float = DRIFT_SHARE_THRESHOLD,
                 min_rows: int = MIN_CURRENT_ROWS) -> dict:
    features = features or MONITORED
    missing = [f for f in features if f not in reference or f not in current]
    if missing:
        raise ValueError(f"columns missing from reference or current data: {missing}")
    if len(current) < min_rows:
        raise ValueError(f"need at least {min_rows} current rows, got {len(current)}")

    per_feature = {}
    for f in features:
        ref, cur = reference[f].dropna(), current[f].dropna()
        ks = stats.ks_2samp(ref, cur)
        p = psi(ref, cur)
        per_feature[f] = {"psi": round(p, 4), "ks_statistic": round(float(ks.statistic), 4),
                          "ks_p_value": float(ks.pvalue), "drifted": bool(p >= psi_threshold)}
    share = sum(v["drifted"] for v in per_feature.values()) / len(features)
    return {
        "drift_detected": bool(share >= share_threshold),
        "share_drifted": round(share, 3),
        "drifted_features": [f for f, v in per_feature.items() if v["drifted"]],
        "n_reference": int(len(reference)), "n_current": int(len(current)),
        "thresholds": {"psi": psi_threshold, "share": share_threshold},
        "features": per_feature,
    }


def write_evidently_report(reference: pd.DataFrame, current: pd.DataFrame,
                           features: list[str], path: Path) -> bool:
    """HTML evidence report (Evidently >= 0.7). Returns False if unavailable."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        log.warning("evidently not installed; skipping the HTML report")
        return False
    definition = DataDefinition(numerical_columns=features)
    snapshot = Report([DataDriftPreset()]).run(
        reference_data=Dataset.from_pandas(reference[features], data_definition=definition),
        current_data=Dataset.from_pandas(current[features], data_definition=definition),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return True


def simulate_shift(df: pd.DataFrame, temperature_delta: float = 0.0,
                   demand_factor: float = 1.0) -> pd.DataFrame:
    """Controlled drift scenario (allowed by the spec when real drift is unavailable)."""
    out = df.copy()
    out["temperature_c"] = out["temperature_c"] + temperature_delta
    for col in ("demand_lag_1", "demand_roll_mean_24"):
        out[col] = out[col] * demand_factor
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-path", default="data/processed/energy_features.parquet")
    ap.add_argument("--reference-fraction", type=float, default=0.70,
                    help="leading share of rows used as reference (the training split)")
    ap.add_argument("--current", help="parquet with recent data; default: random 15%% sample of the reference")
    ap.add_argument("--shift-temperature", type=float, default=0.0)
    ap.add_argument("--demand-factor", type=float, default=1.0)
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    df = pd.read_parquet(args.features_path)
    reference = df.iloc[: int(len(df) * args.reference_fraction)]
    current = pd.read_parquet(args.current) if args.current else reference.sample(frac=0.15, random_state=42)
    current = simulate_shift(current, args.shift_temperature, args.demand_factor)

    result = detect_drift(reference, current)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(result, indent=2))
    write_evidently_report(reference, current, MONITORED, out / "drift_report.html")

    for f, v in result["features"].items():
        log.info("%-22s psi=%.3f ks=%.3f drifted=%s", f, v["psi"], v["ks_statistic"], v["drifted"])
    log.info("share drifted %.2f (threshold %.2f) -> drift_detected=%s",
             result["share_drifted"], DRIFT_SHARE_THRESHOLD, result["drift_detected"])
    return 1 if result["drift_detected"] else 0


if __name__ == "__main__":
    sys.exit(main())
