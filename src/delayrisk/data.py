"""Load the DataCo order-item table, audit every column for leakage, build the order table.

The raw file has one row per order item. Shipping mode, dates and the outcome are
order-level, so the unit we predict for is the order.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import RAW_CSV

# --------------------------------------------------------------------------------------
# Leakage audit: every raw column, whether it is known when the order is created, and why.
# known_at_order_time values:
#   yes   usable as a model input
#   no    only known after shipping or delivery (leaks the answer)
#   label the target itself
#   drop  known, but excluded (personal data, identifier, constant, free text)
# --------------------------------------------------------------------------------------
COLUMN_AUDIT: list[tuple[str, str, str]] = [
    ("Type", "yes", "Payment type, chosen at checkout"),
    ("Days for shipping (real)", "no", "Actual shipping days, known only after delivery; with the scheduled days it reproduces the label exactly"),
    ("Days for shipment (scheduled)", "yes", "Promised lead time, set by shipping mode at order time"),
    ("Benefit per order", "no", "Realised profit; can include post-order adjustments, so treated as not known"),
    ("Sales per customer", "yes", "Line value at order time"),
    ("Delivery Status", "no", "Outcome of delivery ('Late delivery', 'Advance shipping', ...): a copy of the answer"),
    ("Late_delivery_risk", "label", "The dataset's own late flag: our target"),
    ("Category Id", "yes", "Product category"),
    ("Category Name", "yes", "Product category"),
    ("Customer City", "yes", "Customer location"),
    ("Customer Country", "yes", "Customer location"),
    ("Customer Email", "drop", "Personal data (masked in source); never used"),
    ("Customer Fname", "drop", "Personal data; never used"),
    ("Customer Id", "drop", "Identifier; used only as the key for customer history features"),
    ("Customer Lname", "drop", "Personal data; never used"),
    ("Customer Password", "drop", "Personal data (masked in source); never used"),
    ("Customer Segment", "yes", "Consumer / Corporate / Home Office"),
    ("Customer State", "yes", "Customer location"),
    ("Customer Street", "drop", "Personal data; never used"),
    ("Customer Zipcode", "drop", "Fine-grained location, sparse; excluded"),
    ("Department Id", "yes", "Product department"),
    ("Department Name", "yes", "Product department"),
    ("Latitude", "yes", "Store location"),
    ("Longitude", "yes", "Store location"),
    ("Market", "yes", "Destination market"),
    ("Order City", "yes", "Destination city"),
    ("Order Country", "yes", "Destination country"),
    ("Order Customer Id", "drop", "Identifier (duplicate of Customer Id)"),
    ("order date (DateOrders)", "yes", "Order timestamp: defines the time split and calendar features"),
    ("Order Id", "drop", "Identifier; the unit we aggregate to"),
    ("Order Item Cardprod Id", "drop", "Identifier"),
    ("Order Item Discount", "yes", "Discount at order time"),
    ("Order Item Discount Rate", "yes", "Discount at order time"),
    ("Order Item Id", "drop", "Identifier"),
    ("Order Item Product Price", "yes", "Price at order time"),
    ("Order Item Profit Ratio", "no", "Realised profit ratio; treated as not known at order time"),
    ("Order Item Quantity", "yes", "Quantity ordered"),
    ("Sales", "yes", "Line value at order time"),
    ("Order Item Total", "yes", "Line value after discount"),
    ("Order Profit Per Order", "no", "Realised profit; treated as not known at order time"),
    ("Order Region", "yes", "Destination region"),
    ("Order State", "yes", "Destination state"),
    ("Order Status", "no", "Lifecycle status (COMPLETE, CLOSED, CANCELED, ...) updated after the order is placed"),
    ("Order Zipcode", "drop", "Mostly empty"),
    ("Product Card Id", "drop", "Identifier"),
    ("Product Category Id", "drop", "Duplicate of Category Id"),
    ("Product Description", "drop", "Empty in source"),
    ("Product Image", "drop", "URL, no signal"),
    ("Product Name", "drop", "High-cardinality free text; category is used instead"),
    ("Product Price", "drop", "Duplicate of Order Item Product Price"),
    ("Product Status", "drop", "Constant in source"),
    ("shipping date (DateOrders)", "no", "Actual shipping date, known only after the order ships"),
    ("Shipping Mode", "yes", "Standard / Second / First Class / Same Day, chosen at order time"),
]

KNOWN_AT_ORDER_TIME = [c for c, k, _ in COLUMN_AUDIT if k == "yes"]
POST_ORDER_COLUMNS = [c for c, k, _ in COLUMN_AUDIT if k == "no"]
LABEL_COLUMN = "Late_delivery_risk"

# Raw columns the serving path needs per order item (subset of KNOWN_AT_ORDER_TIME + keys).
SERVING_ITEM_COLUMNS = [
    "Order Id",
    "Customer Id",
    "order date (DateOrders)",
    "Type",
    "Shipping Mode",
    "Days for shipment (scheduled)",
    "Market",
    "Order Region",
    "Order Country",
    "Customer Segment",
    "Department Name",
    "Category Name",
    "Order Item Quantity",
    "Order Item Total",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Latitude",
    "Longitude",
]


def audit_table() -> pd.DataFrame:
    return pd.DataFrame(COLUMN_AUDIT, columns=["column", "known_at_order_time", "reason"])


def load_raw(path: Path | str = RAW_CSV) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first (see README)."
        )
    df = pd.read_csv(path, encoding="latin-1")
    audited = {c for c, _, _ in COLUMN_AUDIT}
    missing = audited - set(df.columns)
    extra = set(df.columns) - audited
    if missing or extra:
        raise ValueError(f"Schema changed. Missing: {sorted(missing)}; unaudited: {sorted(extra)}")
    df["order date (DateOrders)"] = pd.to_datetime(df["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
    df["shipping date (DateOrders)"] = pd.to_datetime(df["shipping date (DateOrders)"], format="%m/%d/%Y %H:%M")
    return df


def outcome_table(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per order with the label and the time the outcome becomes known.

    Cancelled shipments have no delivery outcome and are excluded from the labelled set.
    The outcome is treated as known at order time + actual shipping days (the earliest
    moment the dataset says the shipment was complete); history features may only use
    outcomes known strictly before the order being scored.
    """
    g = raw.groupby("Order Id", sort=False)
    out = pd.DataFrame(
        {
            "order_id": g["Order Id"].first(),
            "customer_id": g["Customer Id"].first(),
            "order_ts": g["order date (DateOrders)"].first(),
            "delivery_status": g["Delivery Status"].first(),
            "days_real": g["Days for shipping (real)"].first(),
            "days_scheduled": g["Days for shipment (scheduled)"].first(),
            "late": g[LABEL_COLUMN].first().astype(int),
        }
    ).reset_index(drop=True)
    out["outcome_known_ts"] = out["order_ts"] + pd.to_timedelta(out["days_real"], unit="D")
    out["cancelled"] = out["delivery_status"].eq("Shipping canceled")
    return out
