"""Expected cost of an alert policy, and the threshold that minimises it.

Per order, with p = calibrated late probability and the policy "flag if p >= t":
  flagged, late:      check_cost + (1 - mitigation_rate) * missed_late_cost
  flagged, on time:   check_cost                           (false alarm)
  not flagged, late:  missed_late_cost                     (customer finds out first)
  not flagged, on time: 0
All unit costs are assumptions (config.CostAssumptions); only the counts are measured.
"""
from __future__ import annotations

import numpy as np

from .config import CostAssumptions


def cost_per_1000(y: np.ndarray, flagged: np.ndarray, c: CostAssumptions) -> float:
    y = np.asarray(y).astype(bool)
    f = np.asarray(flagged).astype(bool)
    total = (
        (f & y).sum() * (c.check_cost + (1 - c.mitigation_rate) * c.missed_late_cost)
        + (f & ~y).sum() * c.check_cost
        + (~f & y).sum() * c.missed_late_cost
    )
    return float(1000.0 * total / len(y))


def cost_curve(y: np.ndarray, p: np.ndarray, c: CostAssumptions, grid: np.ndarray | None = None):
    grid = np.linspace(0.0, 1.0, 201) if grid is None else grid
    costs = np.array([cost_per_1000(y, p >= t, c) for t in grid])
    return grid, costs


def best_threshold(y: np.ndarray, p: np.ndarray, c: CostAssumptions) -> tuple[float, float]:
    grid, costs = cost_curve(y, p, c)
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def breakeven_probability(c: CostAssumptions) -> float:
    """Probability above which flagging is cheaper in expectation, for a calibrated model."""
    return c.check_cost / (c.mitigation_rate * c.missed_late_cost)
