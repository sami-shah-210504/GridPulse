"""Promotion and rollback of registered models (Step 15).

Aliases on `gridpulse-demand-model` in the MLflow registry (DagsHub):

    candidate   the newest model that passed the quality gate (train.py or the Airflow DAG)
    production  the approved model; deployments that use the registry take this one
    previous    the model that production replaced: the rollback target

    python -m src.models.promote                     # candidate vs production: promote only if better
    python -m src.models.promote --dry-run           # decide and report, change nothing
    python -m src.models.promote --set-production 4  # make a given version production (first set-up,
                                                     # or roll back to any earlier version)
    python -m src.models.promote --rollback          # swap production and previous

Promotion rule. Both models are downloaded from the registry and scored on the same
data: the current test period of the feature table (the latest 15%, as in training).
The candidate is promoted only if
  1. it passes the quality gate there (R2 >= min_r2 and better than the best seasonal
     baseline), and
  2. there is no production model yet, production no longer passes the gate, or the
     candidate's RMSE is at least MIN_IMPROVEMENT (1%) lower than production's.
A candidate that is already production, equal or worse is not promoted, so retraining
on unchanged data every week does not churn the production model.

Every action writes reports/promotion.json (before and after aliases, the decision, the
reason and the scores) and tags the affected version in the registry. Exit code 0 whether
or not a candidate was promoted; 1 on errors (no candidate, nothing to roll back to,
registry unreachable).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.features.preprocessing import TARGET, time_split
from src.models.baseline import score_baseline
from src.models.evaluate import compute_metrics
from src.utils.config import PROJECT_ROOT, load_config

log = logging.getLogger("gridpulse.promote")
ROOT = Path(PROJECT_ROOT)
MODEL_NAME = "gridpulse-demand-model"          # same as src.models.tracking.MODEL_NAME
CANDIDATE, PRODUCTION, PREVIOUS = "candidate", "production", "previous"
MIN_IMPROVEMENT = 0.01                          # candidate RMSE must be at least 1% lower
BASELINE_LAGS = (168, 24, 1)                    # as in training
REPORT = ROOT / "reports" / "promotion.json"
ALIAS_NOT_SET = ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE")


class PromotionError(Exception):
    pass


# --- the registry ----------------------------------------------------------------

class MlflowRegistry:
    """The few registry operations promotion needs, on the MLflow client."""

    def __init__(self, name: str = MODEL_NAME):
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException

        from src.models import tracking

        if not tracking.setup():
            raise PromotionError("MLFLOW_TRACKING_URI is not set (see .env)")
        self.client, self.name, self._error = MlflowClient(), name, MlflowException

    def version_for(self, alias: str) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(self.name, alias).version)
        except self._error as exc:
            # only "alias not set" means None; an authentication or network error must not
            # look like an empty registry, or promotion would act on a wrong picture.
            # MLflow's own server answers RESOURCE_DOES_NOT_EXIST for an unset alias;
            # DagsHub answers INVALID_PARAMETER_VALUE (found on the first real run).
            if exc.error_code in ALIAS_NOT_SET or exc.get_http_status_code() == 404:
                return None
            raise

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.name, alias, str(version))

    def tag(self, version: str, key: str, value: str) -> None:
        try:
            self.client.set_model_version_tag(self.name, str(version), key, value)
        except self._error as exc:           # tags are a record only; never block a rollback
            log.warning("could not tag version %s: %s", version, exc)

    def fetch(self, version: str):
        """(model, feature list) of a registered version."""
        from src.serving import model_loader

        with tempfile.TemporaryDirectory() as tmp:
            path = model_loader.download(alias=None, version=str(version), dest_dir=tmp)
            features = json.loads((Path(tmp) / "model_meta.json").read_text())["features"]
            return joblib.load(path), list(features)


# --- evaluation and the decision -------------------------------------------------

def evaluation_period(features_path, cfg: dict) -> pd.DataFrame:
    """The test split of the current feature table: data no model was trained on."""
    df = pd.read_parquet(features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    s = cfg["split"]
    return time_split(df, s["train_frac"], s["val_frac"])[2]


def best_baseline_r2(df: pd.DataFrame) -> float:
    return max(score_baseline(df, f"demand_lag_{k}")["r2"] for k in BASELINE_LAGS)


def score(version: str, model, features: list[str], df: pd.DataFrame, min_r2: float,
          baseline_r2: float) -> dict:
    missing = sorted(set(features) - set(df.columns))
    if missing:
        raise PromotionError(f"version {version} needs features the table does not have: {missing}")
    metrics = compute_metrics(df[TARGET], model.predict(df[features]))
    metrics["passes_gate"] = metrics["r2"] >= min_r2 and metrics["r2"] > baseline_r2
    return {"version": str(version), **metrics}


def decide(candidate: dict | None, production: dict | None,
           min_improvement: float = MIN_IMPROVEMENT) -> tuple[bool, str]:
    if candidate is None:
        return False, "no candidate model"
    if production is not None and candidate["version"] == production["version"]:
        return False, f"version {candidate['version']} is already production"
    if not candidate["passes_gate"]:
        return False, (f"candidate {candidate['version']} fails the quality gate on the current "
                       f"test period (R2 {candidate['r2']:.4f})")
    if production is None:
        return True, "no production model yet"
    if not production["passes_gate"]:
        return True, (f"production {production['version']} no longer passes the quality gate "
                      f"(R2 {production['r2']:.4f}); the candidate does")
    limit = production["rmse"] * (1 - min_improvement)
    if candidate["rmse"] <= limit:
        gain = 1 - candidate["rmse"] / production["rmse"]
        return True, (f"RMSE {candidate['rmse']:.1f} vs {production['rmse']:.1f} "
                      f"({gain:.1%} lower than production)")
    return False, (f"not better: RMSE {candidate['rmse']:.1f} vs production {production['rmse']:.1f}; "
                   f"needs {limit:.1f} or lower ({min_improvement:.0%} improvement)")


# --- actions ---------------------------------------------------------------------

def _aliases(registry) -> dict:
    return {a: registry.version_for(a) for a in (CANDIDATE, PRODUCTION, PREVIOUS)}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _make_production(registry, version: str, reason: str) -> None:
    old = registry.version_for(PRODUCTION)
    if old is not None and old != str(version):
        registry.set_alias(PREVIOUS, old)
    registry.set_alias(PRODUCTION, str(version))
    registry.tag(version, "promoted_at", _now())
    registry.tag(version, "promotion_reason", reason[:250])


def promote(registry, df: pd.DataFrame, min_r2: float, min_improvement: float = MIN_IMPROVEMENT,
            dry_run: bool = False) -> dict:
    before = _aliases(registry)
    if before[CANDIDATE] is None:
        raise PromotionError("no model has the 'candidate' alias: train or run the pipeline first")
    baseline_r2 = best_baseline_r2(df)
    cand = score(before[CANDIDATE], *registry.fetch(before[CANDIDATE]), df, min_r2, baseline_r2)
    prod = None
    if before[PRODUCTION] is not None:
        prod = (cand if before[PRODUCTION] == before[CANDIDATE] else
                score(before[PRODUCTION], *registry.fetch(before[PRODUCTION]), df, min_r2, baseline_r2))
    promoted, reason = decide(cand, prod, min_improvement)
    if promoted and not dry_run:
        _make_production(registry, before[CANDIDATE], reason)
    return {
        "action": "promote", "dry_run": dry_run, "promoted": promoted and not dry_run,
        "would_promote": promoted, "reason": reason, "before": before, "after": _aliases(registry),
        "evaluation": {"rows": len(df), "start": str(df["timestamp"].min()),
                       "end": str(df["timestamp"].max()), "min_r2": min_r2,
                       "min_improvement": min_improvement, "best_baseline_r2": baseline_r2,
                       "candidate": cand, "production": prod},
    }


def set_production(registry, version: str, reason: str = "set by hand") -> dict:
    before = _aliases(registry)
    _make_production(registry, str(version), reason)
    return {"action": "set-production", "version": str(version), "reason": reason,
            "before": before, "after": _aliases(registry)}


def rollback(registry) -> dict:
    before = _aliases(registry)
    if before[PREVIOUS] is None or before[PREVIOUS] == before[PRODUCTION]:
        raise PromotionError("no previous production model to roll back to "
                             "(use --set-production VERSION to choose one)")
    registry.set_alias(PRODUCTION, before[PREVIOUS])
    if before[PRODUCTION] is not None:
        registry.set_alias(PREVIOUS, before[PRODUCTION])     # rolling back twice undoes it
        registry.tag(before[PRODUCTION], "rolled_back_at", _now())
    registry.tag(before[PREVIOUS], "restored_at", _now())
    return {"action": "rollback", "reason": f"production {before[PRODUCTION]} -> {before[PREVIOUS]}",
            "before": before, "after": _aliases(registry)}


def main(argv=None, registry=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Promote a candidate model or roll production back")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--rollback", action="store_true", help="swap production and previous")
    action.add_argument("--set-production", metavar="VERSION", help="make this version production")
    ap.add_argument("--dry-run", action="store_true", help="decide and report, change nothing")
    ap.add_argument("--min-r2", type=float, default=cfg["model"]["min_r2"])
    ap.add_argument("--min-improvement", type=float, default=MIN_IMPROVEMENT)
    ap.add_argument("--features-path", default=str(ROOT / cfg["data"]["processed_path"]))
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args(argv)
    try:
        registry = registry or MlflowRegistry()
        if args.rollback:
            result = rollback(registry)
        elif args.set_production:
            result = set_production(registry, args.set_production)
        else:
            df = evaluation_period(args.features_path, cfg)
            result = promote(registry, df, args.min_r2, args.min_improvement, args.dry_run)
    except (PromotionError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    result["at"] = _now()
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
