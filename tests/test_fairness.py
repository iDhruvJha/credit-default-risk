import pandas as pd
import pytest

from src.fairness import MIN_ROWS, add_groups, gaps, group_table


def test_groups_from_birth_and_gender():
    scored = pd.DataFrame({"SK_ID_CURR": [1, 2, 3], "TARGET": [0, 1, 0], "p": [0.1] * 3})
    people = pd.DataFrame({
        "SK_ID_CURR": [3, 2, 1],
        "CODE_GENDER": ["XNA", "M", "F"],
        "DAYS_BIRTH": [-365.25 * 61, -365.25 * 30, -365.25 * 29.9],
    })
    df = add_groups(scored, people)
    assert df["age_band"].astype(str).tolist() == ["under 30", "30-39", "60 and over"]
    assert df["gender"].tolist()[:2] == ["female", "male"]
    assert pd.isna(df["gender"].iloc[2])


def test_table_compares_groups_and_skips_small_ones():
    n = MIN_ROWS
    # Group a: half risky, all rejected if risky. Group b: nobody rejected.
    a = pd.DataFrame({"g": "a", "TARGET": [1, 0] * n, "p": [0.9, 0.05] * n})
    b = pd.DataFrame({"g": "b", "TARGET": [1, 0] * n, "p": [0.05, 0.04] * n})
    tiny = pd.DataFrame({"g": "c", "TARGET": [1, 0], "p": [0.5, 0.5]})
    t = group_table(pd.concat([a, b, tiny]), "g", "p", cutoff=0.5, cost_ratio=10)
    assert t.index.tolist() == ["a", "b"]
    assert t.loc["a", "approved_share"] == 0.5
    assert t.loc["b", "approved_share"] == 1.0
    assert t.loc["a", "roc_auc"] == 1.0
    g = gaps(t)
    assert g["approved_share_ratio"] == 0.5
    assert g["defaulters_rejected_gap"] == 1.0
    assert g["good_customers_rejected_gap"] == 0.0
    # Group b predicts 0.045 on average against an actual rate of 0.5.
    assert g["worst_calibration_error"] == pytest.approx(0.455)
