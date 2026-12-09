# 2. System architecture

> Built by Civion to demonstrate our approach. Company and data are illustrative.

![Architecture](architecture.png)

Source: [architecture.svg](architecture.svg)

## Three paths

**Training (offline).** `python -m delayrisk.train` loads the DataCo item table, checks the
schema against the 53-column audit, builds order-level features, joins history features
as of each order's timestamp, splits by order date, fits the logistic regression baseline
and LightGBM, calibrates LightGBM on the validation period, picks the threshold that
minimises expected cost on the validation period, evaluates once on test, and saves one
artifact.

**Serving.** The API (`POST /score`) and the batch CLI call the **same**
`order_features()` function as training. History features come from a snapshot of counts
stored in the artifact instead of the as-of join. The answer is a calibrated risk, a flag
and the top three reasons (TreeSHAP contributions from LightGBM, computed with
`pred_contrib`).

**Monitoring.** The artifact carries a reference profile of the training inputs (decile
bins, category shares) and of the risk score. `delayrisk drift` or `POST /drift` computes
PSI for a batch of recent orders and returns `ok`, `warn` or `alert`. The CLI exits with
code 2 on alert so a scheduler can act on it.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Predict per order, not per item | Shipping mode, dates and the outcome are order-level | Item detail is summarised (lines, quantity, value, departments) |
| Drop every column not known at order time | Otherwise the model learns the answer (ROC-AUC 1.000) | Lower, honest scores |
| History features with an outcome delay | A delivery outcome is only known once it has arrived | Needs the order timestamp and actual days in the history store |
| Time-based split, test touched once | Matches how the model will be used: trained on the past, scoring the future | Fewer training rows than a random split |
| Calibration fitted on validation, not train | Train scores are over-confident | Validation rows are not used for fitting the trees |
| Threshold by expected cost | A flag has to be worth the check it triggers | Depends on assumed unit costs, so they are surfaced in `/model` |
| One `joblib` artifact | Model, calibrator, threshold, categories, snapshot and drift profile always travel together | Python-only; acceptable at this scale |
| No MLflow | One model, plain-file artifacts, metrics in `reports/metrics.json` | Add a registry when there are several models or teams |
| Unseen categories become missing | The API keeps answering for a new country | It reports them in `unseen_categories` so the caller knows |

## Components

| Module | Responsibility |
|---|---|
| `data.py` | Column audit, raw load with schema check, outcome table |
| `features.py` | Order features, as-of history join, `HistorySnapshot`, model frame |
| `model.py` | LightGBM settings, baseline, calibrator, `DelayRiskModel` artifact, reasons |
| `cost.py` | Expected cost per 1,000 orders, threshold search, break-even probability |
| `drift.py` | Reference profile, PSI, status bands, simulated shift |
| `train.py` | The full pipeline and every reported number |
| `score.py`, `api.py`, `cli.py` | Serving path, HTTP API, command line and HTML ops view |
