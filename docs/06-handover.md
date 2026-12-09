# 6. Handover

> Built by Civion to demonstrate our approach. Company and data are illustrative.

## What is handed over

* The package `delayrisk` (training, serving, monitoring) with 14 automated tests.
* A trained artifact you can rebuild from scratch in about 10 seconds.
* The column audit, the results in `reports/metrics.json` and the figures behind every
  number in the README.
* This documentation set and the [model card](MODEL_CARD.md).

## What a client team must own

| Item | Owner | First action |
|---|---|---|
| Cost assumptions in `config.py` | Customer Operations lead | Replace the three assumed costs with real ones; rerun training |
| The First Class promise (1 day promised, always 2) | Commercial / operations | Decide: change the promise, or change the process |
| The Same Day noon cut-off | Warehouse lead | Confirm whether it is a real cut-off; publish it to customers if so |
| Daily drift check | Whoever runs the scheduler | Wire `delayrisk drift` with alerting on exit code 2 |
| Weekly retrain | Data or IT owner | Schedule `python -m delayrisk.train`, move split dates forward |
| Acting on flags | Customer Operations | Agree what a "proactive check" is and how it is recorded |

## Before using this on a real client's data

1. Rerun the leakage audit on their columns; every system has its own post-event fields.
2. Confirm when a delivery outcome becomes known in their systems. The history features
   depend on it.
3. Replace the cost assumptions and show the client the sensitivity table.
4. Re-check the weak segments. If, as here, transit time inside a service level is
   unpredictable from order data, say so and look for better inputs (carrier, lane
   capacity, warehouse workload) before promising accuracy.

## Open items

* No user interface beyond the HTML ops view; a Streamlit page could reuse `score_items`.
* No experiment tracker; add MLflow if several models are compared over time.
* The API has no authentication. Put it behind the client's gateway.
