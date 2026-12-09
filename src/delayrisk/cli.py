"""Command line. Examples:

  delayrisk train                                   # full pipeline, writes artifacts/ and reports/
  delayrisk score-order examples/order.json         # one order (same JSON as the API)
  delayrisk batch new_items.csv --out flagged.csv --html ops_view.html
  delayrisk drift recent_items.csv                  # exit code 2 on alert
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import pandas as pd

from . import drift
from .config import ARTIFACTS
from .features import order_features, to_model_frame
from .model import DelayRiskModel
from .score import order_payload_to_items, score_items


def _load(args) -> DelayRiskModel:
    return DelayRiskModel.load(Path(args.artifacts))


def _read_items(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:  # the original DataCo export is latin-1
        df = pd.read_csv(path, encoding="latin-1")
    df["order date (DateOrders)"] = pd.to_datetime(df["order date (DateOrders)"])
    return df


def cmd_train(args) -> int:
    from .train import main

    main()
    return 0


def cmd_score_order(args) -> int:
    m = _load(args)
    order = json.loads(Path(args.json).read_text())
    out = score_items(m, order_payload_to_items(order)).iloc[0]
    print(
        json.dumps(
            {
                "order_id": int(out["order_id"]),
                "late_risk": float(out["late_risk"]),
                "flag": bool(out["flag"]),
                "threshold": m.threshold,
                "reasons": out["reasons"],
            },
            indent=2,
        )
    )
    return 0


def cmd_batch(args) -> int:
    m = _load(args)
    scored = score_items(m, _read_items(args.items))
    scored = scored.sort_values("late_risk", ascending=False)
    flat = scored.assign(reasons=scored["reasons"].map(lambda rs: "; ".join(r["label"] for r in rs)))
    flat.to_csv(args.out, index=False)
    print(f"scored {len(scored)} orders, flagged {int(scored['flag'].sum())} (threshold {m.threshold:.3f}) -> {args.out}")
    if args.html:
        Path(args.html).write_text(ops_view_html(scored, m), encoding="utf-8")
        print(f"ops view -> {args.html}")
    return 0


def cmd_drift(args) -> int:
    m = _load(args)
    orders = m.snapshot.apply(order_features(_read_items(args.items)))
    X = to_model_frame(orders, m.categories)
    rep = drift.check(m.drift_profile, X, m.raw_proba(X))
    status = drift.summary(rep)
    print(rep.round(4).to_string(index=False))
    print(f"\nDRIFT STATUS: {status.upper()} ({len(X)} orders)")
    return 2 if status == "alert" else 0


def ops_view_html(scored: pd.DataFrame, m: DelayRiskModel) -> str:
    flagged = scored[scored["flag"]].head(200)
    rows = []
    for _, r in flagged.iterrows():
        reasons = "<br>".join(
            f"{html.escape(x['label'])}: <b>{html.escape(str(x['value']))}</b>" for x in r["reasons"]
        )
        rows.append(
            f"<tr><td>{r['order_id']}</td><td>{r['order_ts']:%Y-%m-%d %H:%M}</td>"
            f"<td>{html.escape(str(r['shipping_mode']))}</td><td>{html.escape(str(r['order_region']))}</td>"
            f"<td class=n>{r['late_risk']:.0%}</td><td>{reasons}</td></tr>"
        )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Flagged orders: late delivery risk</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#191919;background:#fafaf8}}
h1{{font-size:20px;margin:0 0 4px}} p{{color:#666;margin:0 0 16px;font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:13px;background:#fff}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #e6e6e6;vertical-align:top}}
th{{font-weight:600;color:#666}} td.n{{font-variant-numeric:tabular-nums;font-weight:600}}
footer{{margin-top:16px;font-size:12px;color:#666}}
</style></head><body>
<h1>Orders flagged for a proactive check</h1>
<p>{int(scored['flag'].sum())} of {len(scored)} orders at or above the alert threshold of {m.threshold:.1%}
(chosen to minimise expected cost under the stated assumptions). Highest risk first, top 200 shown.
Reasons are the inputs that pushed this order's risk up the most.</p>
<table><thead><tr><th>Order</th><th>Placed</th><th>Shipping mode</th><th>Region</th><th>Late risk</th><th>Why</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<footer>Built by Civion to demonstrate our approach. Company and data are illustrative.
Data: DataCo Smart Supply Chain (CC BY 4.0).</footer></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="delayrisk")
    ap.add_argument("--artifacts", default=str(ARTIFACTS))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train").set_defaults(fn=cmd_train)
    s = sub.add_parser("score-order")
    s.add_argument("json")
    s.set_defaults(fn=cmd_score_order)
    b = sub.add_parser("batch")
    b.add_argument("items")
    b.add_argument("--out", default="flagged.csv")
    b.add_argument("--html")
    b.set_defaults(fn=cmd_batch)
    d = sub.add_parser("drift")
    d.add_argument("items")
    d.set_defaults(fn=cmd_drift)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
