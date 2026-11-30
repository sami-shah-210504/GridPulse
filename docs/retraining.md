# Retraining, promotion and rollback (Step 15)

```
weekly Airflow run (pipelines/airflow/dags/gridpulse_training_dag.py)
  data -> validate -> features -> check_drift (inputs changed?)          ┐
                               -> check_performance (accuracy worse?)    ┴-> retrain?
     retrain: Kubeflow pipeline -> quality gate -> register "candidate" -> promote_candidate
                                                                             | better than production?
                                                                             |   yes: "production" = candidate, old one kept as "previous"
                                                                             |   no:  production unchanged
rollback (by hand, any time):  python -m src.models.promote --rollback
```

## Triggers

| Check | Command | Retrains when |
| --- | --- | --- |
| Input drift | `python -m src.monitoring.monitor` | PSI shows a significant shift in at least 30% of the monitored inputs (exit 99) |
| Live accuracy | `python -m src.monitoring.performance` | On the latest 168 labelled hours, the served model's RMSE is more than 1.5 x its recorded test RMSE (exit 98). R2 is reported only: a single week's narrow spread of demand lowers it even for ordinary errors |
| By hand | Trigger the DAG with `force_retrain: true` | Always |

Drift says the inputs changed; it does not say the model got worse. The accuracy check
uses actual demand, which is known once each hour has passed, so it answers that directly.
Simulation: `python -m src.monitoring.performance --demand-factor 1.2` (actual demand 20%
above what the inputs suggest) is reported as degraded.

## Registry aliases (`gridpulse-demand-model` on DagsHub)

| Alias | Set by | Meaning |
| --- | --- | --- |
| `candidate` | `train.py`, or the DAG's `register_candidate` | Newest model that passed the quality gate |
| `production` | `promote` | The approved model |
| `previous` | `promote` | What production replaced: the rollback target |

## Promotion rule

`python -m src.models.promote` downloads the candidate and the production model from the
registry and scores both on the same data, the current test period of the feature table:

1. the candidate must pass the quality gate there (R2 >= 0.95 and better than the best
   seasonal baseline);
2. it becomes production if there is no production model yet, if production no longer
   passes the gate, or if its RMSE is at least 1% lower than production's.

Otherwise production stays as it is. The 1% margin keeps a weekly retrain on unchanged
data from replacing production with an equivalent model. The result is written to
`reports/promotion.json` and the version is tagged `promoted_at` and `promotion_reason`.

```bash
python -m src.models.promote --dry-run           # what would happen, nothing changes
python -m src.models.promote                     # promote if better
python -m src.models.promote --set-production 4  # first set-up: record the model already deployed
python -m src.models.promote --rollback          # production <-> previous (run again to undo)
```

## Deploying the production model

The deploy workflow builds the image with the DVC model by default. With the input
`model_alias: production` it downloads the registry's production model instead (see
docs/aws_deployment.md), so a promotion or a rollback reaches AWS with one approved run.
Rolling back the running service to an earlier image without any registry change is still
the `image_tag` input (section 13B.8 of the report).
