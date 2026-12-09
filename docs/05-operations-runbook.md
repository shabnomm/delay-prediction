# 5. Operations runbook

> Built by Civion to demonstrate our approach. Company and data are illustrative.

## Setup from a clean clone

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py   # verifies the CSV you placed in data/raw/ (or --mirror)
python -m delayrisk.train         # writes artifacts/ and reports/
pytest -q                         # runs on a synthetic fixture, no dataset needed
```

## Daily jobs

| Job | Command | When | Healthy result |
|---|---|---|---|
| Score new orders | `delayrisk batch new_items.csv --out flagged.csv --html ops_view.html` | Every few hours, or call the API per order | Flag rate close to the rate in `reports/metrics.json` |
| Drift check | `delayrisk drift last_7_days_items.csv` | Daily | Exit code 0. Exit code 2 means at least one PSI ≥ 0.25 |
| Refresh history | rerun `python -m delayrisk.train` | Weekly, or on drift alert | New `artifacts/model_meta.json` with a newer `history_snapshot_as_of` |

## Serving the API

```bash
uvicorn delayrisk.api:app --host 0.0.0.0 --port 8000
# DELAYRISK_ARTIFACTS=/path/to/artifacts overrides the model folder
```

`GET /health` is the liveness probe. `GET /model` shows which model version is loaded,
its threshold and the cost assumptions behind it.

## When the drift check alerts

1. Read the report: which features moved. A shift in `shipping_mode` or `scheduled_days`
   usually means a business change (new contract, new service level), not a data bug.
2. If an input column is suddenly all missing or has new codes, fix the feed first.
   The API returns `unseen_categories` for codes it has never seen.
3. If the change is real, retrain. The time-based split dates in `config.py` move forward
   so the newest months become the test period.
4. Compare the new `reports/metrics.json` with the previous one before switching the
   artifact. Do not deploy a model whose test ROC-AUC or Brier score is worse without a
   written reason.

## When not to trust the score

* For order types the training data never saw (new market, new shipping mode).
* After a process change that alters lead times, until the model has been retrained on
  data from after the change.
* For segments listed as weak in [MODEL_CARD.md](MODEL_CARD.md).

## Rollback

Artifacts are plain files. Keep the previous `artifacts/` folder; to roll back, point
`DELAYRISK_ARTIFACTS` at it and restart the API.
