"""Input-drift monitoring: compare recent data against the training reference.

The drift DECISION is computed here (PSI + KS test per feature) so it does not
depend on Evidently's output format. Evidently is used to produce the HTML
report as human-readable evidence, and is optional at run time.

By default the reference is the first 70% of the feature table (the training
split) and the current data is the last 15% (the test period), so the check
compares genuinely later data with what the model was trained on.

Exit codes:
    0   no drift
    99  drift detected. Airflow's BashOperator marks exit code 99 as "skipped",
        not "failed", so drift is never retried as an error. A DAG can also read
        reports/drift_report.json and branch on "drift_detected".
    1   error (bad arguments, missing columns, too few rows, unreadable file)

PSI decides; the KS statistic and p-value are reported for information only.
With thousands of rows the KS test gives p close to 0 for trivially small
shifts, so a fixed PSI threshold is the more stable decision rule.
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
EXIT_NO_DRIFT, EXIT_DRIFT, EXIT_ERROR = 0, 99, 1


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
        "decision_rule": "psi",
        "features": per_feature,
    }


def write_evidently_report(reference: pd.DataFrame, current: pd.DataFrame,
                           features: list[str], path: Path) -> bool:
    """HTML evidence report (Evidently >= 0.7). Returns False if unavailable.

    Evidently is told to use the same rule as detect_drift() (PSI per column,
    threshold PSI_THRESHOLD, dataset drift at DRIFT_SHARE_THRESHOLD). Without this
    it applies its own defaults (Wasserstein distance, 50% of columns) and the HTML
    can disagree with drift_report.json. Evidently bins differently, so per-column
    scores can differ slightly; drift_report.json is the decision of record.
    """
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        log.warning("evidently not installed; skipping the HTML report")
        return False
    definition = DataDefinition(numerical_columns=features)
    preset = DataDriftPreset(num_method="psi", num_threshold=PSI_THRESHOLD,
                             drift_share=DRIFT_SHARE_THRESHOLD)
    snapshot = Report([preset]).run(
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


def _period(df: pd.DataFrame) -> dict | None:
    if "timestamp" not in df or df.empty:
        return None
    return {"start": str(df["timestamp"].min()), "end": str(df["timestamp"].max())}


def split_reference_current(df: pd.DataFrame, reference_fraction: float,
                            current_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference = leading share of rows; current = trailing share (later in time)."""
    if not 0 < reference_fraction < 1 or not 0 < current_fraction < 1:
        raise ValueError("fractions must be between 0 and 1")
    if reference_fraction + current_fraction > 1:
        raise ValueError("reference and current periods must not overlap")
    if "timestamp" in df:
        df = df.sort_values("timestamp")
    n = len(df)
    # same boundary rule as time_split(), so with the default fractions the current
    # data is exactly the test split the model was evaluated on
    return df.iloc[: int(n * reference_fraction)], df.iloc[int(n * (1 - current_fraction)):]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-path", default="data/processed/energy_features.parquet")
    ap.add_argument("--reference-fraction", type=float, default=0.70,
                    help="leading share of rows used as reference (the training split)")
    ap.add_argument("--current-fraction", type=float, default=0.15,
                    help="trailing share of rows used as current data (the test period)")
    ap.add_argument("--current", help="parquet with recent data instead of the trailing share")
    ap.add_argument("--shift-temperature", type=float, default=0.0,
                    help="simulated drift: degrees added to temperature in the current data")
    ap.add_argument("--demand-factor", type=float, default=1.0,
                    help="simulated drift: factor applied to the demand features")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--no-html", action="store_true", help="skip the Evidently HTML report")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    try:
        df = pd.read_parquet(args.features_path)
        reference, current = split_reference_current(
            df, args.reference_fraction, args.current_fraction)
        if args.current:
            current = pd.read_parquet(args.current)
        simulated = args.shift_temperature != 0 or args.demand_factor != 1
        current = simulate_shift(current, args.shift_temperature, args.demand_factor)
        result = detect_drift(reference, current)
    except (OSError, ValueError) as exc:
        log.error("drift check failed: %s", exc)
        return EXIT_ERROR

    result["reference_period"] = _period(reference)
    result["current_period"] = _period(current)
    result["current_source"] = args.current or f"last {args.current_fraction:.0%} of {args.features_path}"
    result["simulated_shift"] = ({"temperature_delta": args.shift_temperature,
                                  "demand_factor": args.demand_factor} if simulated else None)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(result, indent=2))
    if not args.no_html:
        write_evidently_report(reference, current, MONITORED, out / "drift_report.html")

    unknown = {"start": "?", "end": "?"}
    rp, cp = result["reference_period"] or unknown, result["current_period"] or unknown
    log.info("reference %s -> %s (%d rows)", rp["start"], rp["end"], result["n_reference"])
    log.info("current   %s -> %s (%d rows)%s", cp["start"], cp["end"], result["n_current"],
             " [simulated shift]" if simulated else "")
    for f, v in result["features"].items():
        log.info("%-22s psi=%.3f ks=%.3f drifted=%s", f, v["psi"], v["ks_statistic"], v["drifted"])
    log.info("share drifted %.2f (threshold %.2f) -> drift_detected=%s",
             result["share_drifted"], DRIFT_SHARE_THRESHOLD, result["drift_detected"])
    return EXIT_DRIFT if result["drift_detected"] else EXIT_NO_DRIFT


if __name__ == "__main__":
    sys.exit(main())
