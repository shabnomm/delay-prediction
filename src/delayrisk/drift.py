"""Input drift check: Population Stability Index (PSI) of each feature, recent vs training.

PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%).
Bands (config): < 0.10 stable, 0.10-0.25 warn, >= 0.25 alert.
Numeric features use deciles of the training data; categorical features use the
training categories plus an "other" bucket for anything new.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PSI_ALERT, PSI_WARN
from .features import CATEGORICAL, NUMERIC

EPS = 1e-4

# Features that move with the calendar by design: the month, and running counts that only
# grow (a customer's order count, deliveries on record). They are reported as "info" and
# do not raise the overall status; everything else can.
INFO_ONLY = {"order_month", "customer_prior_orders", "customer_prior_known", "lane_prior_known"}


@dataclass
class DriftProfile:
    numeric_edges: dict[str, list[float]]
    numeric_ref: dict[str, list[float]]
    categorical_ref: dict[str, dict[str, float]]
    score_edges: list[float]
    score_ref: list[float]

    @classmethod
    def fit(cls, X: pd.DataFrame, scores: np.ndarray) -> "DriftProfile":
        edges, ref = {}, {}
        for c in NUMERIC:
            e = np.unique(np.nanquantile(X[c].astype(float), np.linspace(0, 1, 11)))
            edges[c] = e.tolist()
            ref[c] = _hist(X[c].astype(float).to_numpy(), e).tolist()
        cat = {c: X[c].astype("string").fillna("<missing>").value_counts(normalize=True).to_dict() for c in CATEGORICAL}
        se = np.unique(np.quantile(scores, np.linspace(0, 1, 11)))
        return cls(edges, ref, cat, se.tolist(), _hist(scores, se).tolist())

    def to_dict(self) -> dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, d: dict) -> "DriftProfile":
        return cls(**d)


def _hist(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    values = values[~np.isnan(values)]
    if len(edges) < 2:
        return np.array([1.0])
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    return counts / max(counts.sum(), 1.0)


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(np.asarray(ref, float), EPS, None)
    cur = np.clip(np.asarray(cur, float), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def band(value: float) -> str:
    return "alert" if value >= PSI_ALERT else "warn" if value >= PSI_WARN else "ok"


def check(profile: DriftProfile, X: pd.DataFrame, scores: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for c in NUMERIC:
        e = np.asarray(profile.numeric_edges[c])
        rows.append((c, "numeric", psi(profile.numeric_ref[c], _hist(X[c].astype(float).to_numpy(), e))))
    for c in CATEGORICAL:
        ref_map = profile.categorical_ref[c]
        cur_map = X[c].astype("string").fillna("<missing>").value_counts(normalize=True).to_dict()
        levels = list(ref_map)
        ref = [ref_map[k] for k in levels] + [0.0]
        cur = [cur_map.get(k, 0.0) for k in levels] + [sum(v for k, v in cur_map.items() if k not in ref_map)]
        rows.append((c, "categorical", psi(ref, cur)))
    if scores is not None:
        e = np.asarray(profile.score_edges)
        rows.append(("predicted_risk", "score", psi(profile.score_ref, _hist(np.asarray(scores, float), e))))
    out = pd.DataFrame(rows, columns=["feature", "kind", "psi"])
    out["status"] = [("info" if f in INFO_ONLY else band(v)) for f, v in zip(out["feature"], out["psi"])]
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def summary(report: pd.DataFrame) -> str:
    worst = report["status"].map({"info": 0, "ok": 0, "warn": 1, "alert": 2}).max()
    return {0: "ok", 1: "warn", 2: "alert"}[int(worst)]


def simulate_mode_shift(orders: pd.DataFrame, share_first_class: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Simulated business change: a large share of orders move to First Class shipping
    (for example a new customer contract). Scheduled days follow the new mode."""
    rng = np.random.default_rng(seed)
    shifted = orders.copy()
    move = rng.random(len(shifted)) < share_first_class
    shifted.loc[move, "shipping_mode"] = "First Class"
    shifted.loc[move, "scheduled_days"] = 1.0
    return shifted
