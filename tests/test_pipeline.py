"""End-to-end on synthetic data: training, cost logic, drift alert, CLI and API."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from delayrisk import cost
from delayrisk.config import CostAssumptions
from delayrisk.drift import DriftProfile, check, simulate_mode_shift, summary
from delayrisk.model import DelayRiskModel

ORDER = {
    "order_id": 999999,
    "customer_id": 12,
    "order_ts": "2017-07-15T10:30:00",
    "payment_type": "DEBIT",
    "shipping_mode": "First Class",
    "scheduled_days": 1,
    "market": "Pacific Asia",
    "order_region": "South Asia",
    "order_country": "Asia",
    "customer_segment": "Consumer",
    "lines": [{"department": "Fitness", "quantity": 2, "unit_price": 50.0, "total": 95.0, "discount_rate": 0.05}],
}


def test_cost_formula_by_hand():
    c = CostAssumptions(check_cost=10, missed_late_cost=100, mitigation_rate=0.5)
    y = np.array([1, 1, 0, 0])
    flag = np.array([1, 0, 1, 0])
    # 1 caught late (10+50) + 1 missed late (100) + 1 false alarm (10) = 170 per 4 orders
    assert cost.cost_per_1000(y, flag, c) == pytest.approx(170 / 4 * 1000)
    assert cost.breakeven_probability(c) == pytest.approx(0.2)


def test_threshold_tracks_breakeven_for_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    c = CostAssumptions()
    t, _ = cost.best_threshold(y, p, c)
    assert abs(t - cost.breakeven_probability(c)) < 0.03


def test_training_run_writes_everything(trained):
    art, rep, res = trained
    assert (art / "model.joblib").exists() and (rep / "metrics.json").exists()
    for f in ["calibration.png", "cost_curve.png", "roc_pr.png", "leakage.png"]:
        assert (rep / "figures" / f).exists()
    m = res["models"]
    assert m["lightgbm_calibrated"]["test"]["n"] == res["data"]["sizes"]["test"]
    # leaky columns reproduce the label: near-perfect, which is the point of the warning
    assert res["leakage_experiments"][0]["roc_auc"] > 0.99
    assert 0 <= res["threshold"]["threshold"] <= 1


def test_simulated_shift_triggers_alert(trained):
    art, _, res = trained
    assert res["drift"]["simulated_first_class_shift"]["status"] == "alert"


def test_drift_is_quiet_on_same_distribution():
    import pandas as pd

    from delayrisk.features import CATEGORICAL, NUMERIC

    rng = np.random.default_rng(1)
    n = 20_000
    X = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC})
    for c in CATEGORICAL:
        X[c] = rng.choice(["a", "b", "c"], size=n)
    prof = DriftProfile.fit(X.iloc[: n // 2], rng.random(n // 2))
    assert summary(check(prof, X.iloc[n // 2 :], rng.random(n // 2))) == "ok"
    shifted = simulate_mode_shift(X.assign(shipping_mode="Standard Class", scheduled_days=4.0), 0.5)
    prof2 = DriftProfile.fit(X.assign(shipping_mode="Standard Class", scheduled_days=4.0), rng.random(n))
    assert summary(check(prof2, shifted)) == "alert"


def test_cli_score_and_batch(trained, raw, tmp_path):
    from delayrisk.cli import main

    art, _, _ = trained
    order_file = tmp_path / "order.json"
    order_file.write_text(json.dumps(ORDER))
    assert main(["--artifacts", str(art), "score-order", str(order_file)]) == 0
    items = raw[raw["Order Id"] <= 200]
    items.to_csv(tmp_path / "items.csv", index=False)
    assert main(["--artifacts", str(art), "batch", str(tmp_path / "items.csv"), "--out", str(tmp_path / "f.csv"), "--html", str(tmp_path / "o.html")]) == 0
    assert "Built by Civion" in (tmp_path / "o.html").read_text(encoding="utf-8")


def test_api(trained, raw):
    from fastapi.testclient import TestClient

    art, _, _ = trained
    os.environ["DELAYRISK_ARTIFACTS"] = str(art)
    from delayrisk import api

    api.get_model.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/score", json=ORDER)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["late_risk"] <= 1.0
    assert body["flag"] == (body["late_risk"] >= body["threshold"])
    assert all(x["contribution"] > 0 for x in body["reasons"])
    bad = dict(ORDER, shipping_mode="Teleport")
    assert client.post("/score", json=bad).status_code == 422
    assert client.post("/score", json=dict(ORDER, lines=[])).status_code == 422
    items = raw[raw["Order Id"] <= 300].copy()
    items["order date (DateOrders)"] = items["order date (DateOrders)"].astype(str)
    cols = ["Order Id", "Customer Id", "order date (DateOrders)", "Type", "Shipping Mode", "Days for shipment (scheduled)",
            "Market", "Order Region", "Order Country", "Customer Segment", "Department Name", "Category Name",
            "Order Item Quantity", "Order Item Total", "Order Item Discount Rate", "Order Item Product Price", "Latitude", "Longitude"]
    r = client.post("/drift", json={"items": items[cols].to_dict("records")})
    assert r.status_code == 200 and r.json()["status"] in {"ok", "warn", "alert"}


def test_model_roundtrip(trained):
    art, _, _ = trained
    m = DelayRiskModel.load(art)
    assert m.metadata["test_n"] > 0
