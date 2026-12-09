"""Paths, split dates and the business assumptions used to pick the alert threshold.

Every cost figure here is an ASSUMPTION for the fictional Northlane Logistics, not a
measurement. They are kept in one place so a real client can replace them and rerun.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RANDOM_STATE = 42


@dataclass(frozen=True)
class SplitDates:
    """Time-based split. Orders are assigned by order timestamp.

    train:      order_ts <  valid_start
    validation: valid_start <= order_ts < test_start   (early stopping, calibration, threshold)
    test:       test_start  <= order_ts < test_end      (touched once, for the reported numbers)
    after:      order_ts >= test_end                    (the source data changes shape here:
                orders become single-item with different products, so this window is
                used as a real drift case, not for model selection)
    """

    valid_start: str = "2017-01-01"
    test_start: str = "2017-05-01"
    test_end: str = "2017-10-01"


@dataclass(frozen=True)
class CostAssumptions:
    """Illustrative unit costs. Labelled assumptions, not measured.

    check_cost: one proactive check by Customer Operations on a flagged order
                (15 minutes at an assumed loaded rate of $30/hour = $7.50).
    missed_late_cost: a late order nobody warned the customer about
                (complaint handling, service credit, account risk): assumed $60.
    mitigation_rate: share of the missed-late cost avoided when ops knew in advance
                (re-book, warn the customer, expedite): assumed 50%.
    """

    check_cost: float = 7.50
    missed_late_cost: float = 60.0
    mitigation_rate: float = 0.50

    def to_dict(self) -> dict:
        return asdict(self)


SPLIT = SplitDates()
COSTS = CostAssumptions()

# Population Stability Index bands used by the drift check.
PSI_WARN = 0.10
PSI_ALERT = 0.25
