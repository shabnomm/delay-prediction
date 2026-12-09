"""Training and evaluation pipeline. Run: python -m delayrisk.train

Writes:
  artifacts/model.joblib, artifacts/model_meta.json     (the deployable model)
  reports/metrics.json                                   (every number in the README)
  reports/leakage_audit.csv, reports/*.csv               (tables)
  reports/figures/*.png                                  (calibration, cost curve, ...)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import cost as costmod
from . import drift
from .config import ARTIFACTS, COSTS, FIGURES, RANDOM_STATE, REPORTS, SPLIT, CostAssumptions, SplitDates
from .data import POST_ORDER_COLUMNS, audit_table, load_raw, outcome_table
from .features import CATEGORICAL, FEATURES, HistorySnapshot, add_history_asof, order_features, to_model_frame
from .model import (
    Calibrator,
    DelayRiskModel,
    as_object,
    baseline_logreg,
    choose_calibrator,
    fit_lgbm,
)


def metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y)
    return {
        "n": int(len(y)),
        "late_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, np.clip(p, 0, 1))), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
        "accuracy_at_0.5": round(float(accuracy_score(y, p >= threshold)), 4),
    }


def build_dataset(raw: pd.DataFrame, split: SplitDates):
    outcomes = outcome_table(raw)
    orders = order_features(raw)
    delivered = outcomes[~outcomes["cancelled"]]
    train_mask_out = delivered["order_ts"] < pd.Timestamp(split.valid_start)
    prior = float(delivered.loc[train_mask_out, "late"].mean())
    orders = add_history_asof(orders, delivered, prior)
    df = orders.merge(outcomes[["order_id", "late", "cancelled", "days_real", "outcome_known_ts"]], on="order_id")
    df = df[~df["cancelled"]].reset_index(drop=True)
    ts = df["order_ts"]
    df["split"] = np.select(
        [
            ts < pd.Timestamp(split.valid_start),
            ts < pd.Timestamp(split.test_start),
            ts < pd.Timestamp(split.test_end),
        ],
        ["train", "valid", "test"],
        default="after",
    )
    return df, orders, delivered, prior


def diagnosis(df: pd.DataFrame) -> dict:
    """Where late deliveries come from, per shipping mode (all delivered orders, all periods)."""
    out = {}
    for mode, g in df.groupby("shipping_mode"):
        out[mode] = {
            "orders": int(len(g)),
            "late_rate": round(float(g["late"].mean()), 4),
            "promised_days": sorted(g["scheduled_days"].astype(int).unique().tolist()),
            "actual_days_share": {
                int(k): round(float(v), 4) for k, v in g["days_real"].value_counts(normalize=True).sort_index().items()
            },
        }
    sd = df[df["shipping_mode"] == "Same Day"]
    out["Same Day"]["late_rate_before_noon"] = round(float(sd.loc[sd["order_hour"] < 12, "late"].mean()), 4)
    out["Same Day"]["late_rate_from_noon"] = round(float(sd.loc[sd["order_hour"] >= 12, "late"].mean()), 4)
    out["share_of_late_orders_by_mode"] = (
        df[df["late"] == 1]["shipping_mode"].value_counts(normalize=True).round(4).to_dict()
    )
    return out


def leakage_experiments(raw: pd.DataFrame, df: pd.DataFrame, categories: dict) -> list[dict]:
    """How good the model 'looks' when post-order columns leak in, versus honest setups."""
    from sklearn.model_selection import train_test_split

    post = (
        raw.groupby("Order Id")
        .agg(
            order_status=("Order Status", "first"),
            benefit=("Benefit per order", "sum"),
        )
        .reset_index()
        .rename(columns={"Order Id": "order_id"})
    )
    d = df[df["split"].isin(["train", "valid", "test"])].merge(post, on="order_id")
    y = d["late"].to_numpy()
    X_honest = to_model_frame(d, categories)
    X_leaky = X_honest.copy()
    X_leaky["days_real"] = d["days_real"].astype(float)
    X_leaky["order_status"] = pd.Categorical(d["order_status"])
    X_leaky["benefit"] = d["benefit"].astype(float)

    results = []
    idx = np.arange(len(d))
    tr, te = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    tr, va = train_test_split(tr, test_size=0.1, random_state=RANDOM_STATE, stratify=y[tr])
    for name, X in [("Leaky columns, random split", X_leaky), ("Order-time columns, random split", X_honest)]:
        m = fit_lgbm(X.iloc[tr], y[tr], X.iloc[va], y[va])
        p = m.predict_proba(X.iloc[te])[:, 1]
        results.append({"setup": name, **metrics(y[te], p)})
    return results


def segment_table(test: pd.DataFrame, p: np.ndarray, threshold: float, overall_auc: float) -> pd.DataFrame:
    rows = []
    for col in ["shipping_mode", "market", "customer_segment"]:
        for level, g in test.assign(p=p).groupby(col):
            yy = g["late"].to_numpy()
            flag = g["p"].to_numpy() >= threshold
            auc = roc_auc_score(yy, g["p"]) if 0 < yy.mean() < 1 else float("nan")
            rows.append(
                {
                    "segment": col,
                    "level": level,
                    "n": len(g),
                    "late_rate": round(yy.mean(), 4),
                    "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
                    "recall": round(recall_score(yy, flag, zero_division=0), 4),
                    "precision": round(precision_score(yy, flag, zero_division=0), 4),
                    "flag_rate": round(flag.mean(), 4),
                    "weak_segment": bool((not np.isnan(auc)) and auc < overall_auc - 0.05),
                }
            )
    return pd.DataFrame(rows)


def run(
    raw: pd.DataFrame,
    artifacts_dir: Path = ARTIFACTS,
    reports_dir: Path = REPORTS,
    split: SplitDates = SPLIT,
    costs: CostAssumptions = COSTS,
    figures: bool = True,
    leakage: bool = True,
) -> dict:
    t0 = time.time()
    reports_dir.mkdir(parents=True, exist_ok=True)
    audit_table().to_csv(reports_dir / "leakage_audit.csv", index=False)

    df, orders_all, delivered, prior = build_dataset(raw, split)
    tr, va, te = (df[df["split"] == s] for s in ("train", "valid", "test"))
    categories = {c: sorted(tr[c].astype(str).unique().tolist()) for c in CATEGORICAL}
    X_tr, X_va, X_te = (to_model_frame(d, categories) for d in (tr, va, te))
    y_tr, y_va, y_te = (d["late"].to_numpy() for d in (tr, va, te))

    res: dict = {
        "data": {
            "raw_item_rows": int(len(raw)),
            "orders_total": int(raw["Order Id"].nunique()),
            "orders_cancelled_excluded": int((outcome_table(raw)["cancelled"]).sum()),
            "first_order": str(df["order_ts"].min()),
            "last_order": str(df["order_ts"].max()),
            "split": split.__dict__,
            "sizes": {s: int((df["split"] == s).sum()) for s in ("train", "valid", "test", "after")},
            "late_rate": {s: round(float(df.loc[df["split"] == s, "late"].mean()), 4) for s in ("train", "valid", "test")},
            "post_order_columns_dropped": POST_ORDER_COLUMNS,
            "features": FEATURES,
        },
        "costs_assumed": costs.to_dict(),
    }

    res["diagnosis"] = diagnosis(df)

    # ---- leakage: what a naive notebook would report ------------------------------
    if leakage:
        res["leakage_experiments"] = leakage_experiments(raw, df, categories)

    # ---- models -------------------------------------------------------------------
    rule_va = va["lane_late_rate"].to_numpy()
    rule_te = te["lane_late_rate"].to_numpy()

    lr = baseline_logreg().fit(as_object(X_tr), y_tr)
    lr_va = lr.predict_proba(as_object(X_va))[:, 1]
    lr_te = lr.predict_proba(as_object(X_te))[:, 1]

    gbm = fit_lgbm(X_tr, y_tr, X_va, y_va)
    gb_va_raw = gbm.predict_proba(X_va)[:, 1]
    gb_te_raw = gbm.predict_proba(X_te)[:, 1]

    method, cv_brier = choose_calibrator(gb_va_raw, y_va)
    cal = Calibrator(method).fit(gb_va_raw, y_va)
    gb_va = cal.transform(gb_va_raw)
    gb_te = cal.transform(gb_te_raw)

    res["models"] = {
        "rule_lane_late_rate": {"valid": metrics(y_va, rule_va), "test": metrics(y_te, rule_te)},
        "logistic_regression": {"valid": metrics(y_va, lr_va), "test": metrics(y_te, lr_te)},
        "lightgbm_uncalibrated": {"valid": metrics(y_va, gb_va_raw), "test": metrics(y_te, gb_te_raw)},
        "lightgbm_calibrated": {"test": metrics(y_te, gb_te)},
    }
    sd = (te["shipping_mode"] == "Same Day").to_numpy()
    swap = lr_te.copy()
    swap[sd] = gb_te[sd]
    res["gain_explained_by_same_day"] = {
        "same_day_test_orders": int(sd.sum()),
        "same_day_roc_auc_logreg": round(float(roc_auc_score(y_te[sd], lr_te[sd])), 4),
        "same_day_roc_auc_lightgbm": round(float(roc_auc_score(y_te[sd], gb_te[sd])), 4),
        "logreg_roc_auc_with_lightgbm_same_day_scores": round(float(roc_auc_score(y_te, swap)), 4),
    }
    res["lightgbm"] = {"best_iteration": int(gbm.best_iteration_ or gbm.n_estimators)}
    res["calibration"] = {"method": method, "cv_brier_on_valid": cv_brier}

    # ---- threshold by cost (chosen on validation, reported on test) ----------------
    thr, va_cost = costmod.best_threshold(y_va, gb_va, costs)
    flag_te = gb_te >= thr
    res["threshold"] = {
        "chosen_on": "validation",
        "threshold": thr,
        "breakeven_probability": round(costmod.breakeven_probability(costs), 4),
        "valid_cost_per_1000": round(va_cost, 2),
        "test": {
            "recall": round(float(recall_score(y_te, flag_te)), 4),
            "precision": round(float(precision_score(y_te, flag_te, zero_division=0)), 4),
            "flag_rate": round(float(flag_te.mean()), 4),
            "cost_per_1000_model": round(costmod.cost_per_1000(y_te, flag_te, costs), 2),
            "cost_per_1000_flag_none": round(costmod.cost_per_1000(y_te, np.zeros_like(flag_te), costs), 2),
            "cost_per_1000_flag_all": round(costmod.cost_per_1000(y_te, np.ones_like(flag_te), costs), 2),
            "cost_per_1000_rule": None,
        },
    }
    rthr, _ = costmod.best_threshold(y_va, rule_va, costs)
    res["threshold"]["test"]["cost_per_1000_rule"] = round(costmod.cost_per_1000(y_te, rule_te >= rthr, costs), 2)
    res["threshold"]["rule_threshold"] = rthr

    # if ops can only check a fixed share of orders: take the highest-risk ones
    cap = []
    order = np.argsort(-gb_te, kind="stable")
    for share in (0.05, 0.10, 0.20, 0.30, 0.50):
        k = int(round(share * len(y_te)))
        f = np.zeros(len(y_te), bool)
        f[order[:k]] = True
        cap.append(
            {
                "checked_share": share,
                "orders_checked": k,
                "precision": round(float(y_te[f].mean()), 4),
                "recall": round(float(y_te[f].sum() / y_te.sum()), 4),
                "random_pick_precision": round(float(y_te.mean()), 4),
            }
        )
    res["capacity"] = cap

    # sensitivity of the decision to the cost assumptions
    sens = []
    for miss in (30.0, 60.0, 120.0):
        for check in (3.75, 7.5, 15.0):
            c = CostAssumptions(check_cost=check, missed_late_cost=miss, mitigation_rate=costs.mitigation_rate)
            t, _ = costmod.best_threshold(y_va, gb_va, c)
            f = gb_te >= t
            sens.append(
                {
                    "check_cost": check,
                    "missed_late_cost": miss,
                    "threshold": t,
                    "flag_rate": round(float(f.mean()), 4),
                    "recall": round(float(recall_score(y_te, f)), 4),
                    "cost_model": round(costmod.cost_per_1000(y_te, f, c), 2),
                    "cost_flag_none": round(costmod.cost_per_1000(y_te, np.zeros_like(f), c), 2),
                    "cost_flag_all": round(costmod.cost_per_1000(y_te, np.ones_like(f), c), 2),
                }
            )
    res["cost_sensitivity"] = sens
    pd.DataFrame(sens).to_csv(reports_dir / "cost_sensitivity.csv", index=False)

    # ---- segments -------------------------------------------------------------------
    seg = segment_table(te, gb_te, thr, res["models"]["lightgbm_calibrated"]["test"]["roc_auc"])
    seg.to_csv(reports_dir / "segments.csv", index=False)
    res["weak_segments"] = seg[seg["weak_segment"]][["segment", "level", "n", "roc_auc"]].to_dict("records")

    # ---- drift ----------------------------------------------------------------------
    profile = drift.DriftProfile.fit(X_tr, gbm.predict_proba(X_tr)[:, 1])
    rep_test = drift.check(profile, X_te, gb_te_raw)
    shifted = drift.simulate_mode_shift(te, 0.5)
    X_shift = to_model_frame(shifted, categories)
    rep_shift = drift.check(profile, X_shift, gbm.predict_proba(X_shift)[:, 1])
    rep_test.to_csv(reports_dir / "drift_test_period.csv", index=False)
    rep_shift.to_csv(reports_dir / "drift_simulated_shift.csv", index=False)
    def _drift_summary(rep):
        watched = ["shipping_mode", "scheduled_days", "predicted_risk"]
        return {
            "status": drift.summary(rep),
            "alerting_features": rep[rep["status"] == "alert"]["feature"].tolist(),
            "shipping_features": rep[rep["feature"].isin(watched)].round(4).to_dict("records"),
            "top": rep.head(6).round(4).to_dict("records"),
        }

    res["drift"] = {
        "test_period_vs_train": _drift_summary(rep_test),
        "simulated_first_class_shift": _drift_summary(rep_shift),
    }

    # ---- the "after" window: real change in the source data ----------------------
    af = df[df["split"] == "after"]
    if len(af) > 50 and 0 < af["late"].mean() < 1:
        X_af = to_model_frame(af, categories)
        af_raw = gbm.predict_proba(X_af)[:, 1]
        af_p = cal.transform(af_raw)
        rep_af = drift.check(profile, X_af, af_raw)
        rep_af.to_csv(reports_dir / "drift_after_window.csv", index=False)
        res["drift"]["after_window_vs_train"] = _drift_summary(rep_af)
        res["models"]["lightgbm_calibrated"]["after_window"] = metrics(af["late"].to_numpy(), af_p)

    # ---- importance -----------------------------------------------------------------
    imp = pd.Series(gbm.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    res["top_features_by_gain"] = (imp / imp.sum()).round(4).head(10).to_dict()

    # ---- artifact -------------------------------------------------------------------
    data_end = df["order_ts"].max() + pd.Timedelta(seconds=1)
    snapshot = HistorySnapshot.build(orders_all, delivered, data_end, prior)
    model = DelayRiskModel(
        lgbm=gbm,
        calibrator=cal,
        threshold=thr,
        categories=categories,
        snapshot=snapshot,
        drift_profile=profile,
        costs=costs.to_dict(),
        metadata={
            "model": "LightGBM + " + method + " calibration",
            "trained_on": f"orders before {split.valid_start}",
            "calibrated_on": f"orders {split.valid_start} to {split.test_start}",
            "history_snapshot_as_of": str(data_end),
            "test_roc_auc": res["models"]["lightgbm_calibrated"]["test"]["roc_auc"],
            "test_n": int(len(te)),
        },
    )
    model.save(artifacts_dir)

    if figures:
        from .plots import make_figures

        make_figures(reports_dir / "figures", y_te, gb_te_raw, gb_te, lr_te, rule_te, costs, thr, res)

    res["runtime_seconds"] = round(time.time() - t0, 1)
    (reports_dir / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main() -> None:
    raw = load_raw()
    res = run(raw)
    m = res["models"]
    print(json.dumps({k: v["test"] for k, v in m.items()}, indent=2))
    print("threshold:", json.dumps(res["threshold"], indent=2))
    print("drift:", res["drift"]["test_period_vs_train"]["status"], "/ simulated:", res["drift"]["simulated_first_class_shift"]["status"])


if __name__ == "__main__":
    main()
