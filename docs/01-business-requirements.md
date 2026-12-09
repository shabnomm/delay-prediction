# 1. Business requirements

> Built by Civion to demonstrate our approach. Company and data are illustrative.

## The problem

Northlane Logistics (fictional) learns that a delivery is late when the customer complains.
By then the only options are an apology and a service credit. Customer Operations has no
signal at order time that says which shipments are likely to slip.

## What the business needs

| # | Requirement | How it is met |
|---|---|---|
| R1 | Score every new order for late-delivery risk at the moment it is created | `POST /score` and the batch CLI score from order-time data only |
| R2 | A yes/no flag ops can act on, not just a number | A threshold chosen to minimise expected cost under stated assumptions |
| R3 | The probability must mean what it says ("70%" is late about 70% of the time) | Calibration fitted on a separate validation period, checked on test |
| R4 | Each flag must say why | Top drivers per order from TreeSHAP contributions |
| R5 | Know when the model stops being valid | PSI drift check on inputs and on the risk score, alert exit code |
| R6 | Honest evidence: no leaked columns, no shuffled split | Column-by-column leakage audit; time-based train / validation / test |

## Success measures

Model metrics are measured on a time-based hold-out and reported with the test size
(see [04-testing-and-validation.md](04-testing-and-validation.md)). Cost figures are
**Illustrative**: they multiply measured counts by assumed unit costs, and the formula
is shown next to every figure.

## Assumptions (Illustrative, replace with a client's own)

| Assumption | Value | Basis |
|---|---|---|
| Cost of one proactive check | $7.50 | 15 minutes of a Customer Operations agent at an assumed loaded rate of $30/hour |
| Cost of a late order nobody warned about | $60 | Complaint handling, service credit and account risk; assumed |
| Share of that cost avoided when ops knew in advance | 50% | Re-book, warn the customer, expedite; assumed |

All three live in `src/delayrisk/config.py`. Changing them and rerunning training moves
the threshold; the sensitivity table in the README shows how far.

## Out of scope

Real-time carrier telemetry, route optimisation, deep learning, and any automatic action
on the customer's behalf. The model flags; a person decides.
