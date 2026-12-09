# Case study: predicting late deliveries without fooling ourselves

> **Built by Civion to demonstrate our approach. Company and data are illustrative.**
> Northlane Logistics is a fictional company. The data is the public DataCo Smart Supply
> Chain dataset (CC BY 4.0).

## The situation

Northlane, a fictional freight forwarder, learned about late deliveries from customer
complaints. They wanted a model that warns them when an order is created.

## What we measured first

Before building anything we looked at where lateness comes from. In 62,897 delivered
orders, 57% arrived late. Broken down by shipping mode, the cause was clear in three parts:

* **First Class promised 1 day and always took 2.** 100% late, and 26.6% of all late orders.
* **Same Day had an unwritten noon cut-off.** 0% late before 12:00, 100% late after.
* **Standard and Second Class transit times were spread evenly from 2 to 6 days**, with no
  link to anything known when the order is placed.

## The trap we avoided

Public notebooks on this dataset often report close to 100% accuracy. We reproduced that:
keep the columns only known after delivery, split at random, and the model scores ROC-AUC
1.000. The column `Days for shipping (real)` is the answer in disguise. We audited all 53
columns, dropped the 7 that are only known after the fact, and split by date so the model
is always tested on months it has never seen.

## What we built

* An order-level feature pipeline that uses only information available at order time,
  including the customer's and the lane's track record *as it stood at that moment*.
* A logistic regression baseline and a LightGBM model, with calibrated probabilities.
* An alert threshold chosen by expected cost, with every cost assumption written down.
* SHAP-based reasons on every flag, a FastAPI endpoint, a batch job with an HTML view for
  ops, and a drift check that exits with an alert code.
* A model card that says where the model is no better than chance.

## Results (measured on 8,305 orders from May to September 2017)

| | ROC-AUC | Brier |
|---|---:|---:|
| Rule: lane's past late rate | 0.744 | 0.1887 |
| Logistic regression | 0.750 | 0.1882 |
| **LightGBM, calibrated** | **0.779** | **0.1745** |

* If ops can check only the riskiest 20% of orders, **97.5%** of the orders they check are
  late, against 57.4% for a random pick, and they reach 34% of all late orders.
* Under our stated cost assumptions ($7.50 per check, $60 per unwarned delay, half of it
  avoidable), the model's policy costs $24,518 per 1,000 orders against $34,418 for doing
  nothing (**Illustrative**: measured counts × assumed costs). Checking every order costs
  $24,709, almost as little, because so many orders are late.
* A simulated shift in shipping mix raised a drift alert (PSI 0.84 on shipping mode). A real
  change in the source data from October 2017 also raised one, while the model's accuracy
  held (ROC-AUC 0.783 on 8,043 orders): an alert is a reason to look, not to panic.

## What we told the client

1. Fix the First Class promise. It needs no model, and it accounts for a quarter of late
   orders.
2. Publish or move the Same Day cut-off.
3. Use the model to rank the rest, and spend checks where they pay.
4. For Standard and Second Class, the next gain is new data (carrier, lane capacity,
   warehouse load), not a cleverer algorithm.

The point of this piece is the order of work: measure, find the cause, then build only
what the cause calls for, and report where the model does not help.

Code, data audit, results and documentation: this repository.
