# Model card: late-delivery risk

> Built by Civion to demonstrate our approach. Company and data are illustrative.

| | |
|---|---|
| Model | LightGBM binary classifier (158 trees, early-stopped) + isotonic calibration |
| Version | See `artifacts/model_meta.json` (artifact hash, training window, threshold) |
| Output | Probability that the order arrives after its promised date; flag at the cost-chosen threshold; top three reasons |
| Inputs | 25 features known when the order is created (see [03-api-and-data.md](03-api-and-data.md)) |
| Training data | DataCo Smart Supply Chain (CC BY 4.0), orders from January 2015 to December 2016 |

## Intended use

Score each new order at creation so Customer Operations can check the riskiest ones and
warn customers before they notice. A person acts on the flag; the model takes no action itself.

## Not intended for

* Promising a delivery date to a customer.
* Judging carriers, warehouses or staff. The inputs hold no carrier or staff information.
* Orders from markets, shipping modes or product mixes it has not seen.
* Any use on data other than the source it was trained on without retraining and
  re-running the leakage audit.

## Performance (time-based test set, May to September 2017, n = 8,305, 57.4% late)

| Metric | Value |
|---|---:|
| ROC-AUC | 0.779 |
| PR-AUC | 0.839 |
| Brier score | 0.1745 (0.1758 before calibration) |
| Log loss | 0.501 |
| Accuracy at 0.5 | 72.4% |
| Baseline logistic regression ROC-AUC | 0.750 |
| At the chosen threshold (0.005) | flags 97.5% of orders, recall 100%, precision 58.9% |
| Riskiest 20% of orders | 97.5% of them late, 34.0% of all late orders |

### By segment (test)

| Segment | Orders | Late | ROC-AUC | Note |
|---|---:|---:|---:|---|
| First Class | 1,262 | 100% | n/a | Every order late: promise is 1 day, delivery always 2 |
| Same Day | 460 | 54.3% | 1.000 | Late exactly when placed from 12:00 |
| Second Class | 1,609 | 79.8% | 0.488 | **No better than chance inside this mode** |
| Standard Class | 4,974 | 39.6% | 0.513 | **No better than chance inside this mode** |
| Europe | 5,727 | 57.5% | 0.777 | |
| LATAM | 2,578 | 57.1% | 0.783 | |
| Consumer / Corporate / Home Office | 4,295 / 2,512 / 1,498 | 57.5% / 56.6% / 58.1% | 0.772 / 0.781 / 0.793 | |

## What the model actually learned

By gain, `shipping_mode` (59%), `scheduled_days` (17%) and the lane's past late rate (10%)
carry most of the signal; `order_hour` (2%) carries the Same Day cut-off. Inside Standard
and Second Class the source data's actual transit time is spread evenly from 2 to 6 days
and nothing known at order time predicts it. The model gives those orders about the class
average risk, which is the right answer, not a defect to tune away.

## Limits and risks

* **Most of the risk is policy, not prediction.** A model is not needed to know every First
  Class order will be late. First Class makes up 26.6% of all late orders, and every one
  of them took 2 days against a 1-day promise, so a promise that matched delivery would
  stop them counting as late.
* **Drift.** Geography in the source data rotates by month, so the drift check alerts on
  `market` even in the test period. From October 2017 the basket shape changes
  (single-item orders). The model held up there (ROC-AUC 0.783, Brier 0.1737, n = 8,043),
  but an alert must still be reviewed.
* **Cost assumptions.** The threshold is only as good as the three assumed unit costs.
  `GET /model` shows the ones in use.
* **History snapshot.** Customer and lane history is frozen at training time
  (`history_snapshot_as_of`). Scores for orders older than the snapshot are not valid;
  the scorer warns about them.

## When not to use it

* The drift check reports `alert` on `shipping_mode`, `scheduled_days` or `predicted_risk`.
* The API returns a non-empty `unseen_categories`.
* The business changes promises or cut-offs (the model learned the old ones).
* More than a quarter since the last retrain.

## Data

DataCo Smart Supply Chain for Big Data Analysis, Mendeley Data V5,
doi:10.17632/8gx2fvg2k6.5, CC BY 4.0. Personal fields are masked in the source and not read.
