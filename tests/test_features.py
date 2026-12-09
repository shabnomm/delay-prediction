"""Leakage guards: model inputs are order-time only, and history never sees the future."""
from __future__ import annotations

import numpy as np
import pandas as pd

from delayrisk.data import COLUMN_AUDIT, POST_ORDER_COLUMNS, SERVING_ITEM_COLUMNS, outcome_table
from delayrisk.features import FEATURES, HistorySnapshot, add_history_asof, order_features


def test_every_column_is_audited():
    names = [c for c, _, _ in COLUMN_AUDIT]
    assert len(names) == len(set(names)) == 53
    assert {k for _, k, _ in COLUMN_AUDIT} <= {"yes", "no", "label", "drop"}


def test_serving_inputs_exclude_post_order_columns():
    assert not set(SERVING_ITEM_COLUMNS) & set(POST_ORDER_COLUMNS)
    assert "Late_delivery_risk" not in SERVING_ITEM_COLUMNS


def test_order_features_do_not_change_when_outcomes_change(raw):
    """Scramble every post-order column: order features must be identical."""
    a = order_features(raw)
    scrambled = raw.copy()
    rng = np.random.default_rng(0)
    for c in POST_ORDER_COLUMNS + ["Late_delivery_risk"]:
        scrambled[c] = rng.permutation(scrambled[c].to_numpy())
    b = order_features(scrambled)
    pd.testing.assert_frame_equal(a, b)


def test_history_uses_only_outcomes_known_before_the_order(raw):
    out = outcome_table(raw)
    delivered = out[~out["cancelled"]]
    orders = add_history_asof(order_features(raw), delivered, prior=0.5)
    # brute force for a sample of orders
    ev = delivered.merge(orders[["order_id", "order_region", "shipping_mode"]], on="order_id")
    for _, o in orders.sample(150, random_state=1).iterrows():
        mask = (ev["customer_id"] == o["customer_id"]) & (ev["outcome_known_ts"] < o["order_ts"])
        assert o["customer_prior_known"] == mask.sum()
        lane = (
            (ev["order_region"] == o["order_region"])
            & (ev["shipping_mode"] == o["shipping_mode"])
            & (ev["outcome_known_ts"] < o["order_ts"])
        )
        assert o["lane_prior_known"] == lane.sum()


def test_snapshot_matches_asof_at_the_same_moment(raw):
    """Serving snapshot and training as-of join must agree for an order placed after as_of."""
    out = outcome_table(raw)
    delivered = out[~out["cancelled"]]
    orders = order_features(raw)
    as_of = pd.Timestamp("2016-06-01")
    snap = HistorySnapshot.build(orders, delivered, as_of, prior=0.5)
    probe = orders[orders["order_ts"] >= as_of].head(1).copy()
    probe["order_ts"] = as_of
    hist = add_history_asof(pd.concat([orders[orders["order_ts"] < as_of], probe]), delivered, 0.5).tail(1)
    served = snap.apply(probe)
    for c in ["customer_prior_known", "customer_late_rate", "lane_prior_known", "lane_late_rate"]:
        assert np.isclose(hist[c].iloc[0], served[c].iloc[0]), c


def test_feature_list_has_no_post_order_names():
    banned = ["days_real", "delivery_status", "order_status", "benefit", "profit", "shipping_date", "late_delivery"]
    assert not [f for f in FEATURES if any(b in f for b in banned)]
