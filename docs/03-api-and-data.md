# 3. API and data

> Built by Civion to demonstrate our approach. Company and data are illustrative.

## Data source

**DataCo Smart Supply Chain for Big Data Analysis**, Constante, Silva and Pereira (2019),
Mendeley Data V5, doi:[10.17632/8gx2fvg2k6.5](https://data.mendeley.com/datasets/8gx2fvg2k6/5),
licence **CC BY 4.0**. This is public data from a real (anonymised) retailer's supply chain.
Northlane Logistics is only the framing: these are not Northlane's records.

`scripts/download_data.py` checks the file against the SHA-256 hash Mendeley publishes
(`fa6d022e…8480aa6`). The raw file is not committed.

* One row per order item, 53 columns. Grouped to one row per order (the unit we predict).
* Label: `Late_delivery_risk` (1 when actual shipping days exceed scheduled days).
* Orders with `Delivery Status = Shipping canceled` have no delivery outcome and are
  excluded from training and evaluation.
* Personal fields (names, email, password, street) are masked in the source and are
  never read by the model.

The full column audit is in `reports/leakage_audit.csv` and summarised in the README.

## Features (all known when the order is created)

| Group | Features |
|---|---|
| Shipping | `shipping_mode`, `scheduled_days` |
| Destination | `market`, `order_region`, `order_country` |
| Customer | `customer_segment`, `payment_type` |
| Basket | `n_lines`, `total_qty`, `order_value`, `mean_discount_rate`, `max_unit_price`, `n_departments`, `main_department` |
| Store | `store_lat`, `store_lon` |
| Calendar | `order_hour`, `order_dow`, `order_month`, `is_weekend` |
| History (as of order time) | `customer_prior_orders`, `customer_prior_known`, `customer_late_rate`, `lane_prior_known`, `lane_late_rate` |

History features only count outcomes whose delivery had completed **before** the order
was placed (`order_ts + actual shipping days < this order's timestamp`). Rates are smoothed
towards the training-period late rate. A unit test checks this by brute force.

## API

`uvicorn delayrisk.api:app --port 8000`, interactive docs at `/docs`.

### `POST /score`

```json
{
  "order_id": 99001,
  "customer_id": 12,
  "order_ts": "2018-01-20T10:30:00",
  "payment_type": "DEBIT",
  "shipping_mode": "Second Class",
  "scheduled_days": 2,
  "market": "Europe",
  "order_region": "Western Europe",
  "order_country": "Francia",
  "customer_segment": "Consumer",
  "lines": [
    {"department": "Fan Shop", "category": "Fishing", "quantity": 1,
     "unit_price": 399.98, "total": 379.98, "discount_rate": 0.05}
  ]
}
```

Response: `late_risk` (calibrated probability), `flag` (risk ≥ threshold), `threshold`,
`reasons` (up to three inputs that raised the risk most, with their values and
log-odds contributions) and `unseen_categories` (codes the model never saw in training;
treat the score with care when this is not empty).

Invalid input (unknown shipping mode, no lines, negative quantity) returns `422`.

### `POST /drift`

Body `{"items": [ ...DataCo-style item rows... ]}`. Returns overall `status`
(`ok` / `warn` / `alert`) and PSI per feature and for the risk score.

### `GET /model`, `GET /health`

Model metadata, threshold and cost assumptions; liveness.

## CLI

```text
delayrisk train
delayrisk score-order examples/order.json
delayrisk batch items.csv --out flagged.csv --html ops_view.html
delayrisk drift recent_items.csv        # exit 2 on alert
```

## Artifacts

| File | Contents |
|---|---|
| `artifacts/model.joblib` | LightGBM model, calibrator, threshold, category levels, history snapshot, drift reference profile |
| `artifacts/model_meta.json` | Version metadata, artifact hash, threshold, cost assumptions |
| `reports/metrics.json` | Every number quoted in the README |
