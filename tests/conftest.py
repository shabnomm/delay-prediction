"""A small synthetic table with the DataCo schema, so tests run without the 96 MB file."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delayrisk.config import CostAssumptions, SplitDates
from delayrisk.data import COLUMN_AUDIT

MODES = {"Standard Class": 4, "Second Class": 2, "First Class": 1, "Same Day": 0}
REGIONS = ["West Europe", "Central America", "South Asia", "East Africa"]
MARKETS = {"West Europe": "Europe", "Central America": "LATAM", "South Asia": "Pacific Asia", "East Africa": "Africa"}


def make_raw(n_orders: int = 6000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2015-01-01")
    span = (pd.Timestamp("2017-07-01") - start).total_seconds()
    rows = []
    for oid in range(1, n_orders + 1):
        ts = (start + pd.Timedelta(seconds=float(rng.random() * span))).floor("min")
        mode = rng.choice(list(MODES), p=[0.6, 0.2, 0.15, 0.05])
        region = rng.choice(REGIONS)
        sched = MODES[mode]
        p_late = {"Standard Class": 0.35, "Second Class": 0.75, "First Class": 0.95, "Same Day": 0.45}[mode]
        p_late += 0.1 if region == "South Asia" else 0.0
        late = rng.random() < min(p_late, 0.99)
        real = sched + (int(rng.integers(1, 3)) if late else -int(rng.integers(0, 2)) if sched > 0 else 0)
        real = max(real, 0)
        cancelled = rng.random() < 0.04
        status = "Shipping canceled" if cancelled else ("Late delivery" if real > sched else "Shipping on time")
        cust = int(rng.integers(1, 800))
        for line in range(int(rng.integers(1, 4))):
            price = float(rng.choice([20.0, 50.0, 130.0, 300.0]))
            qty = int(rng.integers(1, 5))
            disc = float(rng.choice([0.0, 0.05, 0.1]))
            rows.append(
                {
                    "Type": rng.choice(["DEBIT", "TRANSFER", "PAYMENT", "CASH"]),
                    "Days for shipping (real)": real,
                    "Days for shipment (scheduled)": sched,
                    "Benefit per order": 10.0,
                    "Sales per customer": price * qty * (1 - disc),
                    "Delivery Status": status,
                    "Late_delivery_risk": int(real > sched and not cancelled),
                    "Category Id": 1,
                    "Category Name": "Cleats",
                    "Customer City": "Caguas",
                    "Customer Country": "Puerto Rico",
                    "Customer Email": "XXXXXXXXX",
                    "Customer Fname": "X",
                    "Customer Id": cust,
                    "Customer Lname": "X",
                    "Customer Password": "XXXXXXXXX",
                    "Customer Segment": rng.choice(["Consumer", "Corporate", "Home Office"]),
                    "Customer State": "PR",
                    "Customer Street": "X",
                    "Customer Zipcode": 725,
                    "Department Id": 2,
                    "Department Name": rng.choice(["Fitness", "Apparel", "Golf"]),
                    "Latitude": 18.2,
                    "Longitude": -66.0,
                    "Market": MARKETS[region],
                    "Order City": "City",
                    "Order Country": region.split()[-1],
                    "Order Customer Id": cust,
                    "order date (DateOrders)": ts,
                    "Order Id": oid,
                    "Order Item Cardprod Id": 1,
                    "Order Item Discount": price * qty * disc,
                    "Order Item Discount Rate": disc,
                    "Order Item Id": oid * 10 + line,
                    "Order Item Product Price": price,
                    "Order Item Profit Ratio": 0.1,
                    "Order Item Quantity": qty,
                    "Sales": price * qty,
                    "Order Item Total": price * qty * (1 - disc),
                    "Order Profit Per Order": 10.0,
                    "Order Region": region,
                    "Order State": "State",
                    "Order Status": "CANCELED" if cancelled else "COMPLETE",
                    "Order Zipcode": np.nan,
                    "Product Card Id": 1,
                    "Product Category Id": 1,
                    "Product Description": np.nan,
                    "Product Image": "http://x",
                    "Product Name": "Item",
                    "Product Price": price,
                    "Product Status": 0,
                    "shipping date (DateOrders)": ts + pd.Timedelta(days=real),
                    "Shipping Mode": mode,
                }
            )
    df = pd.DataFrame(rows)
    assert set(df.columns) == {c for c, _, _ in COLUMN_AUDIT}
    return df


@pytest.fixture(scope="session")
def raw():
    return make_raw()


@pytest.fixture(scope="session")
def split():
    return SplitDates(valid_start="2016-10-01", test_start="2017-01-01", test_end="2017-07-01")


@pytest.fixture(scope="session")
def trained(raw, split, tmp_path_factory):
    from delayrisk.train import run

    art = tmp_path_factory.mktemp("artifacts")
    rep = tmp_path_factory.mktemp("reports")
    res = run(raw, art, rep, split, CostAssumptions(), figures=True, leakage=True)
    return art, rep, res
