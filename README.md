# Delivery delay prediction, production-ready

> **Built by Civion to demonstrate our approach. Company and data are illustrative.**
> The company, Northlane Logistics, is fictional. The data is the public
> [DataCo Smart Supply Chain](https://data.mendeley.com/datasets/8gx2fvg2k6/5) dataset
> (CC BY 4.0), credited below. It is not Northlane's data.

A late-delivery risk model built as a production system, not a notebook: every column
audited for leakage, a time-based split, a baseline to beat, calibrated probabilities, an
alert threshold chosen by cost, a drift check, a model card, and a scoring API and CLI.

![Architecture](docs/architecture.png)

## 1. The failure

Northlane finds out a delivery is late when the customer complains. Today the share of
late orders caught before the customer notices is **0**: nothing scores an order when it
is created.

## 2. The measurement

On the dataset's 62,897 delivered orders (January 2015 to January 2018), **57% arrive
later than promised**. Broken down by shipping mode:

| Shipping mode | Delivered orders | Promised days | Actual days | Late |
|---|---:|---|---|---:|
| First Class | 9,602 | 1 | always 2 | **100%** |
| Second Class | 12,256 | 2 | 2 to 6, about 20% each | 80% |
| Standard Class | 37,632 | 4 | 2 to 6, about 20% each | 40% |
| Same Day | 3,407 | 0 | 0 or 1 | 48% |

Measured from `reports/metrics.json` → `diagnosis`.

## 3. The root cause

Looking at the data before building anything turned up three different causes:

1. **First Class promises a time it never meets.** It promises 1 day, and every one of the
   9,602 orders took 2 days. That is a promise-setting problem. No model is needed to
   predict it; the promise needs fixing.
2. **Same Day has a hidden noon cut-off.** Orders placed before 12:00 were never late (0%).
   Orders placed from 12:00 were always late (100%). The model found this by itself
   (`order_hour` is the top reason on these orders).
3. **Standard and Second Class transit time looks random.** Actual days are spread evenly
   from 2 to 6 whatever the destination, customer, product or day. Inside these two modes
   no order-time column predicts lateness. The model's ROC-AUC there is 0.51 and 0.49 on
   test, which is chance. We report that instead of hiding it.

So the honest headline is: **most of the predictable lateness is a policy problem, and the
rest is close to unpredictable from order data.** The model turns this into a risk score
per order, with reasons, that ops can act on today while the promises get fixed.

## 4. The leakage trap

Many public notebooks on this dataset report 97% to 100% accuracy. They keep columns that
are only known after delivery. Every one of the 53 columns was audited
([reports/leakage_audit.csv](reports/leakage_audit.csv)); 7 are only known after the
order ships or arrives and were dropped:

`Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`, `Order Status`,
`Benefit per order`, `Order Profit Per Order`, `Order Item Profit Ratio`.

`Days for shipping (real)` alone gives the answer away: late means actual days greater
than scheduled days, and that rule matches the label on 100% of delivered orders.

![Leakage](reports/figures/leakage.png)

| Setup (same LightGBM settings) | Test orders | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| Leaky columns kept, random split | 10,971 | **1.000** | **100.0%** |
| Order-time columns only, random split | 10,971 | 0.763 | 71.1% |
| Order-time columns only, time-based split (this model) | 8,305 | 0.779 | 72.4% |

The first row is the fake number. The last row is the number a business can plan with.
The two honest rows use different test sets (random 20% versus the last five months),
so their small difference is not a finding.

## 5. Results

Time-based split by order date. Training: January 2015 to December 2016 (39,950 orders).
Validation: January to April 2017 (6,599), used for early stopping, calibration and the
threshold. **Test: May to September 2017 (8,305 orders), touched once.**
Cancelled shipments (2,855 orders) have no delivery outcome and are excluded.

| Model (test set, n = 8,305, 57.4% late) | ROC-AUC | PR-AUC | Brier | Log loss | Accuracy at 0.5 |
|---|---:|---:|---:|---:|---:|
| Rule: past late rate of the lane (region × shipping mode) | 0.744 | 0.835 | 0.1887 | 0.543 | 69.5% |
| Logistic regression (baseline) | 0.750 | 0.840 | 0.1882 | 0.538 | 70.6% |
| LightGBM, uncalibrated | 0.778 | 0.858 | 0.1758 | 0.507 | 72.1% |
| **LightGBM + isotonic calibration (deployed)** | **0.779** | 0.839 | **0.1745** | **0.501** | **72.4%** |

* LightGBM beats the logistic regression baseline by 0.028 ROC-AUC. Most of the gap is the
  Same Day noon cut-off, an interaction the linear model cannot express: on the 460 Same Day
  test orders logistic regression scores 0.889 ROC-AUC and LightGBM 1.000, and giving the
  baseline LightGBM's Same Day scores alone lifts it from 0.750 to 0.776.
* Calibration: isotonic was chosen over sigmoid by cross-validated Brier score on the
  validation period (0.1767 vs 0.1781). It lowers the test Brier score from 0.1758 to
  0.1745. The model was already close to calibrated, so the gain is small. Isotonic
  calibration groups scores into steps, which is why PR-AUC falls even though ROC-AUC holds.

![Calibration](reports/figures/calibration.png)
![ROC and PR](reports/figures/roc_pr.png)

### Threshold chosen by cost

Unit costs are **assumptions** (Illustrative), set in `src/delayrisk/config.py`:

* a proactive check on a flagged order: **$7.50** (15 minutes at an assumed $30/hour);
* a late order nobody warned about: **$60**;
* knowing in advance avoids **50%** of that cost.

Formula per order: flagged and late = 7.50 + 0.5 × 60; flagged and on time = 7.50;
not flagged and late = 60; not flagged and on time = 0. Counts are measured on the test set; dollar figures are **Illustrative**.

| Policy (test set, n = 8,305) | Orders flagged | Late orders caught | Precision | Cost per 1,000 orders (Illustrative) |
|---|---:|---:|---:|---:|
| Today: no flags | 0% | 0% | – | $34,418 |
| Check every order | 100% | 100% | 57.4% | $24,709 |
| **Model, threshold from validation** | **97.5%** | **100%** | **58.9%** | **$24,518** |

![Cost curve](reports/figures/cost_curve.png)

**Read this honestly.** With 57% of orders late and a check costing an eighth of a missed
delay, almost every order is worth a check. The model's threshold flags everything except
Same Day orders placed before noon, which are never late. That beats checking everything
by only $190 per 1,000 orders (Illustrative). The model earns its keep when checks are
scarce or dear:

| If ops can only check… | Orders checked | Share of them late | Late orders caught |
|---|---:|---:|---:|
| the riskiest 10% | 830 | 100% | 17.4% |
| the riskiest 20% | 1,661 | 97.5% | 34.0% |
| the riskiest 30% | 2,492 | 92.0% | 48.1% |
| the riskiest 50% | 4,152 | 77.9% | 67.9% |
| a random 30% (expected by chance) | 2,492 | 57.4% | 30.0% |

And when the cost assumptions change, the threshold moves
([reports/cost_sensitivity.csv](reports/cost_sensitivity.csv)). Example: a $15 check against
a $60 missed delay gives threshold 0.43. The model then flags 37.6% of orders and catches 58.7%
of late ones, at $29,957 per 1,000 orders, against $32,209 for checking everything and $34,418
for doing nothing (all Illustrative).

### Where the model is weak

| Segment (test) | Orders | Late | ROC-AUC |
|---|---:|---:|---:|
| First Class | 1,262 | 100% | n/a (all late) |
| Same Day | 460 | 54.3% | 1.000 (noon cut-off) |
| Second Class | 1,609 | 79.8% | **0.488** |
| Standard Class | 4,974 | 39.6% | **0.513** |
| Europe | 5,727 | 57.5% | 0.777 |
| LATAM | 2,578 | 57.1% | 0.783 |

Inside Second and Standard Class the score is no better than the class average. See
[docs/MODEL_CARD.md](docs/MODEL_CARD.md) for when not to use it.

### Drift monitoring

PSI per input feature and on the risk score, against the training data (≥ 0.25 alert).

| Check | Shipping mode PSI | Risk score PSI | Status |
|---|---:|---:|---|
| Test period (May to Sep 2017) | 0.0001 | 0.042 | alert on geography only |
| Simulated shift: 50% of test orders moved to First Class | **0.836** | **0.890** | **alert** |
| Real change in the source data (Oct 2017 to Jan 2018) | 0.0001 | 0.059 | alert: basket shape, products, geography |

Two honest observations:

* The test period itself alerts on `market`, `order_region` and `order_country`. In the
  source data each market appears in blocks of months (for example, only Europe from July
  to October 2017), so the geography mix never matches training. The alert is true. It did
  not hurt the model, because lateness depends on shipping mode, not destination.
* From October 2017 the source data changes shape: orders become single-item with
  different products. The drift check flags 13 features. The model's ROC-AUC on those
  8,043 orders is 0.783 and its Brier score 0.1737, about the same as on test, because the
  late mechanism did not change. **A drift alert means "look", not "the model is broken".**
  The runbook says what to check.

## 6. Run it

```bash
python -m venv .venv && .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py      # verify the CSV in data/raw/ (see the script for options)
python -m delayrisk.train            # about 10 seconds; writes artifacts/ and reports/
pytest -q                            # 14 tests, synthetic fixture, no dataset needed

delayrisk score-order examples/order.json
delayrisk batch examples/new_orders_like_2017-09.csv --out flagged.csv --html ops_view.html
delayrisk drift examples/new_orders_like_2017-12.csv     # exit code 2 = alert
uvicorn delayrisk.api:app --port 8000                     # POST /score, POST /drift, GET /model
```

The example files are 300 real orders each from September and December 2017, re-dated to
February to April 2018 with new order IDs, so they stand in for orders placed after the
model's history snapshot.

The batch job writes an HTML view for Customer Operations, highest risk first, with the
reasons behind each flag:

![Ops view](reports/figures/ops_view.png)

Example API answer for a Same Day order placed at 14:20:

```json
{"order_id": 2000001, "late_risk": 1.0, "flag": true, "threshold": 0.005,
 "reasons": [{"label": "Order hour", "value": 14.0, "contribution": 1.2476},
             {"label": "Promised lead time (days)", "value": 0.0, "contribution": 0.9263},
             {"label": "Delivered orders on this lane", "value": 498.0, "contribution": 0.0657}]}
```

## 7. Repository

```
src/delayrisk/   data.py (column audit) · features.py · train.py · model.py · cost.py
                 drift.py · score.py · api.py (FastAPI) · cli.py · plots.py · config.py
tests/           leakage guards, history-as-of check, cost maths, drift, CLI, API
reports/         metrics.json (every number above), tables, figures, ops_view.html
docs/            the six Documentation Standard parts, MODEL_CARD.md, architecture
examples/        order.json and two batches of new orders
```

| Documentation Standard part | File |
|---|---|
| 1. Business Requirements | [docs/01-business-requirements.md](docs/01-business-requirements.md) |
| 2. System Architecture | [docs/02-system-architecture.md](docs/02-system-architecture.md) |
| 3. API and Data | [docs/03-api-and-data.md](docs/03-api-and-data.md) |
| 4. Testing and Validation | [docs/04-testing-and-validation.md](docs/04-testing-and-validation.md) |
| 5. Operations Runbook | [docs/05-operations-runbook.md](docs/05-operations-runbook.md) |
| 6. Handover | [docs/06-handover.md](docs/06-handover.md) |
| Model card | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) |
| Case study | [CASE_STUDY.md](CASE_STUDY.md) |

## Data and credit

Constante, F., Silva, F., Pereira, A. (2019). *DataCo SMART SUPPLY CHAIN FOR BIG DATA
ANALYSIS*. Mendeley Data, V5. doi:10.17632/8gx2fvg2k6.5. Licence CC BY 4.0.
The raw file is not included; `scripts/download_data.py` checks its SHA-256 hash against
the one Mendeley publishes. Personal fields in the source are masked and never read.

Code licence: MIT.

---
*Built by Civion to demonstrate our approach. Company and data are illustrative.*
