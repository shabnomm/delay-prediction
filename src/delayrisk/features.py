"""Feature pipeline. The same code builds features for training, batch scoring and the API.

Two kinds of features:
  * order features: computed from the order's own item rows, all known at creation time;
  * history features: what was known about this customer and this lane (region x shipping
    mode) BEFORE the order was placed. In training they are computed "as of" each order's
    timestamp, using only outcomes whose delivery had completed by then. In serving they
    come from a snapshot of the same counts (HistorySnapshot).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CATEGORICAL = [
    "shipping_mode",
    "market",
    "order_region",
    "order_country",
    "customer_segment",
    "payment_type",
    "main_department",
]
NUMERIC = [
    "scheduled_days",
    "n_lines",
    "total_qty",
    "order_value",
    "mean_discount_rate",
    "max_unit_price",
    "n_departments",
    "store_lat",
    "store_lon",
    "order_hour",
    "order_dow",
    "order_month",
    "is_weekend",
    "customer_prior_orders",
    "customer_prior_known",
    "customer_late_rate",
    "lane_prior_known",
    "lane_late_rate",
]
FEATURES = CATEGORICAL + NUMERIC

CUSTOMER_SMOOTHING = 5.0
LANE_SMOOTHING = 50.0


def order_features(items: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw item rows (DataCo column names) to one row of order features."""
    items = items.copy()
    items["order date (DateOrders)"] = pd.to_datetime(items["order date (DateOrders)"])
    g = items.groupby("Order Id", sort=False)

    dept_value = (
        items.groupby(["Order Id", "Department Name"], sort=False)["Order Item Total"].sum().reset_index()
    )
    main_dept = (
        dept_value.sort_values(["Order Id", "Order Item Total"], ascending=[True, False])
        .drop_duplicates("Order Id")
        .set_index("Order Id")["Department Name"]
    )

    ts = g["order date (DateOrders)"].first()
    out = pd.DataFrame(
        {
            "order_id": g["Order Id"].first(),
            "customer_id": g["Customer Id"].first(),
            "order_ts": ts,
            "shipping_mode": g["Shipping Mode"].first(),
            "market": g["Market"].first(),
            "order_region": g["Order Region"].first(),
            "order_country": g["Order Country"].first(),
            "customer_segment": g["Customer Segment"].first(),
            "payment_type": g["Type"].first(),
            "main_department": main_dept,
            "scheduled_days": g["Days for shipment (scheduled)"].first().astype(float),
            "n_lines": g.size().astype(float),
            "total_qty": g["Order Item Quantity"].sum().astype(float),
            "order_value": g["Order Item Total"].sum().astype(float),
            "mean_discount_rate": g["Order Item Discount Rate"].mean().astype(float),
            "max_unit_price": g["Order Item Product Price"].max().astype(float),
            "n_departments": g["Department Name"].nunique().astype(float),
            "store_lat": g["Latitude"].first().astype(float),
            "store_lon": g["Longitude"].first().astype(float),
        }
    ).reset_index(drop=True)
    out["order_hour"] = out["order_ts"].dt.hour.astype(float)
    out["order_dow"] = out["order_ts"].dt.day_of_week.astype(float)
    out["order_month"] = out["order_ts"].dt.month.astype(float)
    out["is_weekend"] = (out["order_dow"] >= 5).astype(float)
    return out


def _asof_counts(
    queries: pd.DataFrame, events: pd.DataFrame, keys: list[str], prefix: str
) -> pd.DataFrame:
    """For each query row, count events with the same key and event time strictly before
    the query's order_ts. Returns columns {prefix}_known and {prefix}_late aligned to queries."""
    ev = events.sort_values("outcome_known_ts")[keys + ["outcome_known_ts", "late"]].copy()
    ev[f"{prefix}_known"] = ev.groupby(keys).cumcount() + 1
    ev[f"{prefix}_late"] = ev.groupby(keys)["late"].cumsum()
    q = queries[keys + ["order_ts"]].copy()
    q["_row"] = np.arange(len(q))
    q = q.sort_values("order_ts")
    merged = pd.merge_asof(
        q,
        ev.drop(columns="late"),
        left_on="order_ts",
        right_on="outcome_known_ts",
        by=keys,
        direction="backward",
        allow_exact_matches=False,
    ).sort_values("_row")
    res = merged[[f"{prefix}_known", f"{prefix}_late"]].fillna(0.0).reset_index(drop=True)
    return res


def add_history_asof(orders: pd.DataFrame, outcomes: pd.DataFrame, prior: float) -> pd.DataFrame:
    """Training-time history features, strictly as of each order's timestamp.

    orders: output of order_features (all orders, including ones later cancelled)
    outcomes: data.outcome_table rows with a delivery outcome (cancelled removed)
    prior: base late rate from the TRAINING period, used for smoothing
    """
    orders = orders.reset_index(drop=True).copy()
    # Prior orders placed by the customer (needs no label, so no outcome delay).
    first_rank = orders.groupby("customer_id")["order_ts"].rank(method="min") - 1
    orders["customer_prior_orders"] = first_rank.astype(float)

    ev = outcomes.merge(orders[["order_id", "order_region", "shipping_mode"]], on="order_id", how="left")
    cust = _asof_counts(orders, ev, ["customer_id"], "cust")
    lane = _asof_counts(orders, ev, ["order_region", "shipping_mode"], "lane")
    return _finish_history(orders, cust["cust_known"], cust["cust_late"], lane["lane_known"], lane["lane_late"], prior)


def _finish_history(orders, cust_known, cust_late, lane_known, lane_late, prior):
    orders["customer_prior_known"] = np.asarray(cust_known, dtype=float)
    orders["customer_late_rate"] = (np.asarray(cust_late) + CUSTOMER_SMOOTHING * prior) / (
        orders["customer_prior_known"] + CUSTOMER_SMOOTHING
    )
    orders["lane_prior_known"] = np.asarray(lane_known, dtype=float)
    orders["lane_late_rate"] = (np.asarray(lane_late) + LANE_SMOOTHING * prior) / (
        orders["lane_prior_known"] + LANE_SMOOTHING
    )
    return orders


@dataclass
class HistorySnapshot:
    """Counts known at `as_of`, used to build history features at serving time."""

    as_of: str
    prior: float
    customer_orders: dict = field(default_factory=dict)  # customer_id -> orders placed
    customer_outcomes: dict = field(default_factory=dict)  # customer_id -> [known, late]
    lane_outcomes: dict = field(default_factory=dict)  # "region|mode" -> [known, late]

    @classmethod
    def build(cls, orders: pd.DataFrame, outcomes: pd.DataFrame, as_of: pd.Timestamp, prior: float):
        placed = orders[orders["order_ts"] < as_of]
        known = outcomes[outcomes["outcome_known_ts"] < as_of].merge(
            orders[["order_id", "order_region", "shipping_mode"]], on="order_id", how="left"
        )
        cust = known.groupby("customer_id")["late"].agg(["count", "sum"])
        lane = known.groupby(["order_region", "shipping_mode"])["late"].agg(["count", "sum"])
        return cls(
            as_of=str(as_of),
            prior=float(prior),
            customer_orders={str(k): int(v) for k, v in placed.groupby("customer_id").size().items()},
            customer_outcomes={str(k): [int(r["count"]), int(r["sum"])] for k, r in cust.iterrows()},
            lane_outcomes={f"{k[0]}|{k[1]}": [int(r["count"]), int(r["sum"])] for k, r in lane.iterrows()},
        )

    def apply(self, orders: pd.DataFrame) -> pd.DataFrame:
        orders = orders.reset_index(drop=True).copy()
        cid = orders["customer_id"].astype(str)
        orders["customer_prior_orders"] = cid.map(self.customer_orders).fillna(0).astype(float)
        ck = cid.map(lambda c: self.customer_outcomes.get(c, [0, 0]))
        lk = (orders["order_region"].astype(str) + "|" + orders["shipping_mode"].astype(str)).map(
            lambda k: self.lane_outcomes.get(k, [0, 0])
        )
        return _finish_history(
            orders,
            [v[0] for v in ck],
            [v[1] for v in ck],
            [v[0] for v in lk],
            [v[1] for v in lk],
            self.prior,
        )

    def to_dict(self) -> dict:
        return {
            "as_of": self.as_of,
            "prior": self.prior,
            "customer_orders": self.customer_orders,
            "customer_outcomes": self.customer_outcomes,
            "lane_outcomes": self.lane_outcomes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HistorySnapshot":
        return cls(**d)


def to_model_frame(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Select model inputs with fixed category levels (unseen levels become missing)."""
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype("string"), categories=categories[c])
    for c in NUMERIC:
        X[c] = X[c].astype(float)
    return X
