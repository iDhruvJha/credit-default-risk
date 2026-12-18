"""Turn risk scores into approve/reject decisions by business cost."""

import numpy as np
import pandas as pd

# Cost of approving someone who defaults, relative to the cost of rejecting
# someone who would have repaid. An assumption: the dataset has no profit data.
COST_RATIO = 10


def cutoff_for(cost_ratio: float) -> float:
    """Return the risk above which rejecting is cheaper than approving.

    Approving costs p * ratio on average and rejecting costs (1 - p), so they
    are equal at p = 1 / (1 + ratio). This relies on calibrated probabilities.
    """
    return 1 / (1 + cost_ratio)


def decision_summary(y, p, cutoff: float, cost_ratio: float) -> dict[str, float]:
    """Describe what happens if everyone at or above the cutoff is rejected."""
    y, p = np.asarray(y), np.asarray(p)
    approved = p < cutoff
    cost = cost_ratio * (approved & (y == 1)).sum() + (~approved & (y == 0)).sum()
    approve_all = cost_ratio * (y == 1).sum()
    return {
        "cutoff": float(cutoff),
        "approved_share": float(approved.mean()),
        "default_rate_if_approved": float(y[approved].mean()) if approved.any() else 0.0,
        "defaulters_rejected": float((~approved)[y == 1].mean()),
        "good_customers_rejected": float((~approved)[y == 0].mean()),
        "cost_saving_vs_approve_all": float(1 - cost / approve_all),
    }


def best_cutoff(y, p, cost_ratio: float) -> float:
    """Return the cheapest cutoff on this data, to check cutoff_for against."""
    grid = np.arange(0.01, 0.5, 0.005)
    savings = [
        decision_summary(y, p, c, cost_ratio)["cost_saving_vs_approve_all"] for c in grid
    ]
    return float(grid[int(np.argmax(savings))])


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Compare predicted and actual default rates in equal-sized groups."""
    df = pd.DataFrame({"actual": np.asarray(y), "predicted": np.asarray(p)})
    group = pd.qcut(df["predicted"], bins, labels=False, duplicates="drop")
    return df.groupby(group)[["predicted", "actual"]].mean()
