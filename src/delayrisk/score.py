"""Serving path: raw order-item rows in, risk + flag + reasons out.

Uses exactly the same order_features() as training, and the history snapshot saved in
the artifact instead of the as-of join.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .data import SERVING_ITEM_COLUMNS
from .features import order_features
from .model import DelayRiskModel


def validate_items(items: pd.DataFrame) -> None:
    missing = [c for c in SERVING_ITEM_COLUMNS if c not in items.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if items.empty:
        raise ValueError("no order items")


def score_items(model: DelayRiskModel, items: pd.DataFrame, top_reasons: int = 3) -> pd.DataFrame:
    validate_items(items)
    orders = model.snapshot.apply(order_features(items[SERVING_ITEM_COLUMNS]))
    early = int((orders["order_ts"] < pd.Timestamp(model.snapshot.as_of)).sum())
    if early:
        warnings.warn(
            f"{early} order(s) are older than the history snapshot ({model.snapshot.as_of}); "
            "their history features may include their own outcome. Use the training pipeline, "
            "not the serving path, to back-test past orders.",
            stacklevel=2,
        )
    X = model.frame(orders)
    p = model.proba(X)
    out = orders[["order_id", "customer_id", "order_ts", "shipping_mode", "order_region", "scheduled_days"]].copy()
    out["late_risk"] = np.round(p, 4)
    out["flag"] = p >= model.threshold
    out["reasons"] = model.reasons(X, top=top_reasons)
    return out


def order_payload_to_items(order: dict) -> pd.DataFrame:
    """API payload (one order with its lines) to DataCo-style item rows."""
    rows = []
    for line in order["lines"]:
        rows.append(
            {
                "Order Id": order["order_id"],
                "Customer Id": order["customer_id"],
                "order date (DateOrders)": pd.Timestamp(order["order_ts"]),
                "Type": order["payment_type"],
                "Shipping Mode": order["shipping_mode"],
                "Days for shipment (scheduled)": order["scheduled_days"],
                "Market": order["market"],
                "Order Region": order["order_region"],
                "Order Country": order["order_country"],
                "Customer Segment": order["customer_segment"],
                "Department Name": line["department"],
                "Category Name": line.get("category", ""),
                "Order Item Quantity": line["quantity"],
                "Order Item Total": line["total"],
                "Order Item Discount Rate": line.get("discount_rate", 0.0),
                "Order Item Product Price": line["unit_price"],
                "Latitude": order.get("store_lat", np.nan),
                "Longitude": order.get("store_lon", np.nan),
            }
        )
    return pd.DataFrame(rows)
