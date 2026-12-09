# 4. Testing and validation

> Built by Civion to demonstrate our approach. Company and data are illustrative.

## Model validation

| Item | Value |
|---|---|
| Unit | One order (DataCo items grouped by `Order Id`) |
| Label | Late = actual shipping days > scheduled days (`Late_delivery_risk`) |
| Excluded | 2,855 cancelled orders (no delivery outcome) |
| Train | Orders 2015-01-01 to 2016-12-31: 39,950 |
| Validation | 2017-01-01 to 2017-04-30: 6,599 (early stopping, calibration, threshold) |
| Test | 2017-05-01 to 2017-09-30: **8,305, evaluated once** |
| After window | 2017-10-01 to 2018-01-31: 8,043 (source data changes shape; used as a real drift case) |
| Metrics | ROC-AUC, PR-AUC, Brier, log loss, accuracy at 0.5, recall and precision at the chosen threshold, expected cost per 1,000 orders |

All results are in `reports/metrics.json` and summarised in the README. Rerunning
`python -m delayrisk.train` reproduces them (fixed seeds; runs in about 10 seconds).

### Checks on the result itself

* **Leakage check.** The same model with post-order columns scores ROC-AUC 1.000 on a random
  split. That number is treated as a failure, not a result.
* **Baseline check.** LightGBM must beat both a one-feature rule (lane late rate) and
  logistic regression on the test period. It does: 0.779 against 0.744 and 0.750.
* **Calibration check.** Reliability diagram and Brier score before and after calibration
  on the test period (0.1758 → 0.1745).
* **Segment check.** Metrics by shipping mode, market and customer segment are in
  `reports/segments.csv`. Segments with ROC-AUC more than 0.05 below the overall figure are
  marked weak: Second Class (0.488) and Standard Class (0.513).
* **Drift check.** A simulated shift (50% of test orders moved to First Class) must raise an
  alert on `shipping_mode` and on the risk score. It does (PSI 0.836 and 0.890).

## Automated tests

`pytest -q` runs 14 tests in a few seconds on a synthetic table with the DataCo schema, so
they need no download.

| Test | What it protects |
|---|---|
| `test_every_column_is_audited` | No column enters the pipeline without a known-at-order-time decision |
| `test_serving_inputs_exclude_post_order_columns` | The API cannot be fed a leaked column |
| `test_order_features_do_not_change_when_outcomes_change` | Scrambling every post-order column leaves order features identical |
| `test_history_uses_only_outcomes_known_before_the_order` | Brute-force check of the as-of join on 150 orders |
| `test_snapshot_matches_asof_at_the_same_moment` | Serving history equals training history at the same instant |
| `test_feature_list_has_no_post_order_names` | Guard against a leaked feature being added later |
| `test_cost_formula_by_hand` | Cost maths on a hand-worked example |
| `test_threshold_tracks_breakeven_for_calibrated_scores` | With calibrated scores the best threshold is the break-even probability |
| `test_training_run_writes_everything` | Pipeline end to end, figures, leaky setup scores near-perfect |
| `test_simulated_shift_triggers_alert` | Drift alert fires on the simulated shift |
| `test_drift_is_quiet_on_same_distribution` | No false alarm when nothing changed |
| `test_cli_score_and_batch` | CLI scoring, batch file and HTML ops view |
| `test_api` | `/health`, `/score` (valid and invalid input), `/drift` |
| `test_model_roundtrip` | Artifact saves and loads |

## Known limits of the validation

* One dataset, one time split. No repeated rolling-origin evaluation.
* The test period covers only two markets (Europe and LATAM), because of how the source
  data assigns markets to months.
* Cost figures are Illustrative: measured counts multiplied by assumed unit costs.
