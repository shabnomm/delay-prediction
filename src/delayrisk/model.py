"""Model artifact: gradient boosting + calibration + threshold + everything serving needs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RANDOM_STATE
from .drift import DriftProfile
from .features import CATEGORICAL, FEATURES, NUMERIC, HistorySnapshot, to_model_frame

LGBM_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    verbose=-1,
)


def fit_lgbm(X_tr, y_tr, X_va, y_va, params: dict | None = None) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(**(params or LGBM_PARAMS))
    m.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return m


def baseline_logreg() -> Pipeline:
    cat = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="<missing>"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30),
    )
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    pre = ColumnTransformer([("cat", cat, CATEGORICAL), ("num", num, NUMERIC)])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000, C=1.0))])


def as_object(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(object).where(X[c].notna(), "<missing>")
    return X


class Calibrator:
    """Maps raw model probabilities to calibrated ones. Fitted on the validation period."""

    def __init__(self, method: str):
        self.method = method
        self._m = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "isotonic":
            self._m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        elif self.method == "sigmoid":
            self._m = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        else:
            raise ValueError(self.method)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        if self.method == "isotonic":
            return self._m.predict(p)
        return self._m.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def choose_calibrator(p: np.ndarray, y: np.ndarray) -> tuple[str, dict[str, float]]:
    """Pick isotonic or sigmoid by 5-fold cross-validated Brier score on validation data."""
    scores = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    for method in ("sigmoid", "isotonic"):
        errs = []
        for tr, te in skf.split(p.reshape(-1, 1), y):
            c = Calibrator(method).fit(p[tr], y[tr])
            errs.append(np.mean((c.transform(p[te]) - y[te]) ** 2))
        scores[method] = float(np.mean(errs))
    return min(scores, key=scores.get), scores


READABLE = {
    "shipping_mode": "Shipping mode",
    "market": "Market",
    "order_region": "Destination region",
    "order_country": "Destination country",
    "customer_segment": "Customer segment",
    "payment_type": "Payment type",
    "main_department": "Main product department",
    "scheduled_days": "Promised lead time (days)",
    "n_lines": "Order lines",
    "total_qty": "Total quantity",
    "order_value": "Order value",
    "mean_discount_rate": "Average discount rate",
    "max_unit_price": "Highest unit price",
    "n_departments": "Product departments in order",
    "store_lat": "Store latitude",
    "store_lon": "Store longitude",
    "order_hour": "Order hour",
    "order_dow": "Order weekday (0=Mon)",
    "order_month": "Order month",
    "is_weekend": "Placed at the weekend",
    "customer_prior_orders": "Customer's earlier orders",
    "customer_prior_known": "Customer's delivered orders on record",
    "customer_late_rate": "Customer's past late rate",
    "lane_prior_known": "Delivered orders on this lane",
    "lane_late_rate": "Past late rate on this lane (region x mode)",
}


@dataclass
class DelayRiskModel:
    lgbm: lgb.LGBMClassifier
    calibrator: Calibrator
    threshold: float
    categories: dict
    snapshot: HistorySnapshot
    drift_profile: DriftProfile
    costs: dict
    metadata: dict

    # ---- scoring -------------------------------------------------------------------
    def frame(self, orders_with_history: pd.DataFrame) -> pd.DataFrame:
        return to_model_frame(orders_with_history, self.categories)

    def raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.lgbm.predict_proba(X)[:, 1]

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.transform(self.raw_proba(X))

    def reasons(self, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """Per-order TreeSHAP contributions (log-odds of the uncalibrated model).
        Returns the features that pushed risk up the most, with their values."""
        contrib = self.lgbm.predict(X, pred_contrib=True)[:, :-1]
        out = []
        for i in range(len(X)):
            order = np.argsort(-contrib[i])[:top]
            out.append(
                [
                    {
                        "feature": FEATURES[j],
                        "label": READABLE.get(FEATURES[j], FEATURES[j]),
                        "value": _jsonable(X.iloc[i, j]),
                        "contribution": round(float(contrib[i, j]), 4),
                    }
                    for j in order
                    if contrib[i, j] > 0
                ]
            )
        return out

    # ---- persistence ---------------------------------------------------------------
    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.joblib"
        joblib.dump(self, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        card = dict(self.metadata, artifact_sha256_12=digest, threshold=self.threshold, costs=self.costs)
        (directory / "model_meta.json").write_text(json.dumps(card, indent=2, default=str))
        return path

    @staticmethod
    def load(directory: Path) -> "DelayRiskModel":
        return joblib.load(directory / "model.joblib")


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    return None if pd.isna(v) else str(v)
