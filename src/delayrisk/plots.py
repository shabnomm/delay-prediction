"""Static figures for the README (matplotlib, PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import cost as costmod  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.dpi": 150,
    }
)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_figures(out: Path, y, p_raw, p_cal, p_lr, p_rule, costs, threshold, res) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = len(y)

    # 1. Reliability diagram, before and after calibration
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfectly calibrated")
    for p, name, col in [(p_raw, "LightGBM, uncalibrated", ORANGE), (p_cal, "LightGBM, calibrated", BLUE)]:
        fy, fx = calibration_curve(y, p, n_bins=10, strategy="quantile")
        brier = np.mean((p - y) ** 2)
        ax.plot(fx, fy, marker="o", ms=5, color=col, label=f"{name} (Brier {brier:.4f})")
    ax.set_xlabel("Predicted late probability")
    ax.set_ylabel("Observed late share")
    ax.set_title(f"Calibration on the time-based test set (n={n:,})")
    ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, out / "calibration.png")

    # 2. Cost curve with the chosen threshold
    grid, curve = costmod.cost_curve(y, p_cal, costs)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(grid, curve, color=BLUE, label="Calibrated LightGBM, flag if p >= t")
    none = costmod.cost_per_1000(y, np.zeros(n), costs)
    allf = costmod.cost_per_1000(y, np.ones(n), costs)
    ax.axhline(none, color=INK2, lw=1, ls=":")
    ax.text(0.01, none, " flag none (today)", va="bottom", ha="left", color=INK2, fontsize=8.5)
    ax.axhline(allf, color=INK2, lw=1, ls="--")
    ax.text(0.99, allf, "check every order ", va="bottom", ha="right", color=INK2, fontsize=8.5)
    tc = costmod.cost_per_1000(y, p_cal >= threshold, costs)
    ax.plot([threshold], [tc], marker="o", ms=8, color=ORANGE, zorder=5)
    ax.annotate(
        f"chosen on validation: t={threshold:.3f}\n${tc:,.0f} per 1,000 orders",
        (threshold, tc),
        xytext=(12, 18),
        textcoords="offset points",
        fontsize=8.5,
        color=INK,
    )
    ax.set_xlabel("Alert threshold t")
    ax.set_ylabel("Expected cost per 1,000 orders ($, illustrative)")
    ax.set_title(f"Expected cost by threshold, test set (n={n:,})")
    ax.legend(loc="center right", fontsize=8.5)
    _save(fig, out / "cost_curve.png")

    # 3. ROC and PR, three models
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    models = [
        (p_rule, f"Rule: lane late rate (AUC {res['models']['rule_lane_late_rate']['test']['roc_auc']:.3f})", AQUA),
        (p_lr, f"Logistic regression (AUC {res['models']['logistic_regression']['test']['roc_auc']:.3f})", ORANGE),
        (p_cal, f"LightGBM calibrated (AUC {res['models']['lightgbm_calibrated']['test']['roc_auc']:.3f})", BLUE),
    ]
    for p, name, col in models:
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=col, label=name)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=col, label=name.split(" (")[0])
    axes[0].plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test set")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].axhline(y.mean(), color=INK2, lw=1, ls="--")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall, test set")
    axes[1].legend(loc="upper right", fontsize=8)
    _save(fig, out / "roc_pr.png")

    # 4. The leakage trap
    if "leakage_experiments" in res:
        rows = res["leakage_experiments"] + [
            {
                "setup": "Order-time columns, time split (this model)",
                "accuracy_at_0.5": res["models"]["lightgbm_calibrated"]["test"]["accuracy_at_0.5"],
                "roc_auc": res["models"]["lightgbm_calibrated"]["test"]["roc_auc"],
            }
        ]
        fig, ax = plt.subplots(figsize=(7.2, 2.8))
        labels = [r["setup"] for r in rows][::-1]
        vals = [r["roc_auc"] for r in rows][::-1]
        cols = [BLUE if "time split" in l else ORANGE if "Leaky" in l else "#9c9c9c" for l in labels]
        ax.barh(labels, vals, color=cols, height=0.55)
        for i, v in enumerate(vals):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0.5, 1.05)
        ax.set_xlabel("ROC-AUC on held-out orders")
        ax.set_title("Why the 'too good' number is fake")
        ax.grid(axis="y", visible=False)
        _save(fig, out / "leakage.png")
