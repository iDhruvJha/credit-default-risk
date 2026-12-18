import numpy as np
import pytest

from src.cutoff import best_cutoff, calibration_table, cutoff_for, decision_summary


def test_summary_counts_both_mistakes():
    # Rejects the last two: one defaulter and one good customer.
    s = decision_summary([0, 1, 0, 1], [0.1, 0.1, 0.6, 0.6], cutoff=0.5, cost_ratio=10)
    assert s["approved_share"] == 0.5
    assert s["default_rate_if_approved"] == 0.5
    assert s["defaulters_rejected"] == 0.5
    assert s["good_customers_rejected"] == 0.5
    # Cost is 10 + 1, against 20 for approving everyone.
    assert s["cost_saving_vs_approve_all"] == pytest.approx(1 - 11 / 20)


@pytest.mark.parametrize("ratio", [5, 10, 20])
def test_formula_matches_search_when_calibrated(ratio):
    rng = np.random.default_rng(0)
    p = rng.beta(1, 8, 400_000)
    y = rng.random(p.size) < p
    assert best_cutoff(y, p, ratio) == pytest.approx(cutoff_for(ratio), abs=0.02)
    table = calibration_table(y, p)
    assert np.allclose(table["predicted"], table["actual"], atol=0.01)
