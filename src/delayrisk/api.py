"""Scoring API. Run: uvicorn delayrisk.api:app --port 8000

POST /score   one order with its lines -> late risk, flag, top reasons
POST /drift   a batch of recent orders (item rows) -> PSI report against training data
GET  /health  liveness
GET  /model   model metadata, threshold and the cost assumptions it was chosen with
"""
from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import drift
from .config import ARTIFACTS
from .features import order_features, to_model_frame
from .model import DelayRiskModel
from .score import order_payload_to_items, score_items

app = FastAPI(title="Delivery delay risk", version="1.0.0")


@lru_cache(maxsize=1)
def get_model() -> DelayRiskModel:
    return DelayRiskModel.load(Path(os.environ.get("DELAYRISK_ARTIFACTS", ARTIFACTS)))


class Line(BaseModel):
    department: str
    category: str = ""
    quantity: int = Field(gt=0)
    unit_price: float = Field(ge=0)
    total: float = Field(ge=0)
    discount_rate: float = Field(0.0, ge=0, le=1)


class Order(BaseModel):
    order_id: int
    customer_id: int
    order_ts: datetime
    payment_type: Literal["DEBIT", "TRANSFER", "PAYMENT", "CASH"]
    shipping_mode: Literal["Standard Class", "Second Class", "First Class", "Same Day"]
    scheduled_days: int = Field(ge=0, le=10)
    market: str
    order_region: str
    order_country: str
    customer_segment: str
    store_lat: float | None = None
    store_lon: float | None = None
    lines: list[Line] = Field(min_length=1)


class Reason(BaseModel):
    feature: str
    label: str
    value: float | str | None
    contribution: float


class Score(BaseModel):
    order_id: int
    late_risk: float
    flag: bool
    threshold: float
    reasons: list[Reason]
    unseen_categories: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def model_info():
    m = get_model()
    return {**m.metadata, "threshold": m.threshold, "costs_assumed": m.costs}


@app.post("/score", response_model=Score)
def score(order: Order):
    m = get_model()
    items = order_payload_to_items(order.model_dump())
    out = score_items(m, items).iloc[0]
    unseen = [
        f"{k}={v}"
        for k, v in {
            "shipping_mode": order.shipping_mode,
            "market": order.market,
            "order_region": order.order_region,
            "order_country": order.order_country,
            "customer_segment": order.customer_segment,
        }.items()
        if str(v) not in m.categories[k]
    ]
    return Score(
        order_id=int(out["order_id"]),
        late_risk=float(out["late_risk"]),
        flag=bool(out["flag"]),
        threshold=m.threshold,
        reasons=out["reasons"],
        unseen_categories=unseen,
    )


class DriftRequest(BaseModel):
    items: list[dict] = Field(min_length=1)


@app.post("/drift")
def drift_check(req: DriftRequest):
    m = get_model()
    try:
        items = pd.DataFrame(req.items)
        orders = m.snapshot.apply(order_features(items))
    except (KeyError, ValueError) as e:
        raise HTTPException(422, f"bad items: {e}") from e
    X = to_model_frame(orders, m.categories)
    rep = drift.check(m.drift_profile, X, m.raw_proba(X))
    return {"status": drift.summary(rep), "n_orders": len(X), "features": rep.round(4).to_dict("records")}
