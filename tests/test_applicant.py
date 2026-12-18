import numpy as np
import pytest

from src.applicant import fill, share_below, typical


@pytest.fixture
def d():
    return {
        "features": ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
                     "CNT_FAM_MEMBERS", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
                     "DAYS_EMPLOYED", "NOT_EMPLOYED", "FLAG_OWN_CAR", "OWN_CAR_AGE",
                     "WALLSMATERIAL_MODE", "BUREAU_COUNT", "BUREAU_ACTIVE_COUNT",
                     "BUREAU_ACTIVE_SHARE", "CARD_USE_MEAN",
                     "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_ANNUITY",
                     "CREDIT_TO_GOODS", "INCOME_PER_PERSON", "EXT_MEAN", "EXT_MIN", "EXT_MAX"],
        "median": {"AMT_INCOME_TOTAL": 100.0, "AMT_CREDIT": 500.0, "AMT_ANNUITY": 25.0,
                   "AMT_GOODS_PRICE": 450.0, "CNT_FAM_MEMBERS": 2.0, "EXT_SOURCE_1": 0.5,
                   "EXT_SOURCE_2": 0.6, "EXT_SOURCE_3": 0.5, "DAYS_EMPLOYED": -1000.0,
                   "NOT_EMPLOYED": 0.0, "OWN_CAR_AGE": 9.0, "BUREAU_COUNT": 4.0,
                   "BUREAU_ACTIVE_COUNT": 1.0, "BUREAU_ACTIVE_SHARE": 0.25,
                   "CARD_USE_MEAN": 0.1, "CREDIT_TO_INCOME": 5.0, "ANNUITY_TO_INCOME": 0.2,
                   "CREDIT_TO_ANNUITY": 20.0, "CREDIT_TO_GOODS": 1.1,
                   "INCOME_PER_PERSON": 50.0, "EXT_MEAN": 0.5, "EXT_MIN": 0.4, "EXT_MAX": 0.6},
        "mode": {"FLAG_OWN_CAR": "N", "WALLSMATERIAL_MODE": "Panel"},
        "categories": {"FLAG_OWN_CAR": ["N", "Y"], "WALLSMATERIAL_MODE": ["Panel"]},
        "missing_share": {"EXT_SOURCE_1": 0.56, "OWN_CAR_AGE": 0.66,
                          "WALLSMATERIAL_MODE": 0.51},
        "history_groups": {"bureau": ["BUREAU_COUNT", "BUREAU_ACTIVE_COUNT",
                                      "BUREAU_ACTIVE_SHARE"],
                           "previous": [], "card": ["CARD_USE_MEAN"]},
        "new_applicant_risk_percentiles": list(np.linspace(0.0, 1.0, 101)),
    }


@pytest.fixture(autouse=True)
def fill_missing_shares(d):
    for c in d["features"]:
        d["missing_share"].setdefault(c, 0.0)


def test_typical_leaves_rare_and_absent_history_missing(d):
    x = typical(d, {"bureau": True, "card": False})
    assert x.columns.tolist() == d["features"]
    assert x.loc[0, "AMT_CREDIT"] == 500
    assert np.isnan(x.loc[0, "EXT_SOURCE_1"])  # missing for most applicants
    assert np.isnan(x.loc[0, "CARD_USE_MEAN"])  # no card
    assert x.loc[0, "BUREAU_COUNT"] == 4
    assert x["WALLSMATERIAL_MODE"].dtype == object  # empty but still text
    assert np.isnan(typical(d, {})["BUREAU_COUNT"].iloc[0])


def test_fill_recomputes_ratios_and_employment(d):
    x = fill(typical(d, {"bureau": True}), {
        "AMT_CREDIT": 1000.0, "AMT_INCOME_TOTAL": 200.0, "EXT_SOURCE_2": 0.2,
        "years_employed": None, "FLAG_OWN_CAR": "N", "OWN_CAR_AGE": 5,
        "BUREAU_COUNT": 5, "BUREAU_ACTIVE_COUNT": 2,
    })
    row = x.iloc[0]
    assert row["CREDIT_TO_INCOME"] == 5.0
    assert row["CREDIT_TO_GOODS"] == pytest.approx(1000 / 450)
    assert row["EXT_MEAN"] == pytest.approx((0.2 + 0.5) / 2)  # score 1 is missing
    assert row["NOT_EMPLOYED"] == 1 and np.isnan(row["DAYS_EMPLOYED"])
    assert np.isnan(row["OWN_CAR_AGE"])  # no car, so no car age
    assert row["BUREAU_ACTIVE_SHARE"] == 0.4
    assert fill(typical(d, {}), {"years_employed": 2})["DAYS_EMPLOYED"].iloc[0] == \
        pytest.approx(-730.5)


def test_fill_rejects_unknown_fields(d):
    with pytest.raises(KeyError):
        fill(typical(d, {}), {"NOT_A_FEATURE": 1})


def test_share_below(d):
    assert share_below(0.25, d) == pytest.approx(0.25)


def test_link_moves_related_history_with_entered_value(d):
    d["features"] += ["INST_LATE_SHARE_LAST_YEAR", "INST_DAYS_LATE_MEAN"]
    d["median"].update({"INST_LATE_SHARE_LAST_YEAR": 0.0, "INST_DAYS_LATE_MEAN": 0.0})
    d["missing_share"].update({"INST_LATE_SHARE_LAST_YEAR": 0.0, "INST_DAYS_LATE_MEAN": 0.0})
    d["history_groups"]["previous"] = ["INST_LATE_SHARE_LAST_YEAR", "INST_DAYS_LATE_MEAN"]
    d["linked"] = {"INST_LATE_SHARE_LAST_YEAR": {
        "edges": [0, 1e-9, 0.5, 1 + 1e-9],
        "medians": [{"INST_LATE_SHARE_LAST_YEAR": 0.0, "INST_DAYS_LATE_MEAN": 0.0},
                    {"INST_LATE_SHARE_LAST_YEAR": 0.2, "INST_DAYS_LATE_MEAN": 3.0},
                    None],
    }}
    row = fill(typical(d, {"previous": True}), {"INST_LATE_SHARE_LAST_YEAR": 0.3}, d).iloc[0]
    assert row["INST_DAYS_LATE_MEAN"] == 3.0  # moved with it
    assert row["INST_LATE_SHARE_LAST_YEAR"] == 0.3  # the entered value wins
    # A bin with too few applicants leaves the typical values alone.
    row = fill(typical(d, {"previous": True}), {"INST_LATE_SHARE_LAST_YEAR": 0.9}, d).iloc[0]
    assert row["INST_DAYS_LATE_MEAN"] == 0.0
    # No such history: nothing to move.
    row = fill(typical(d, {"previous": False}), {}, d).iloc[0]
    assert np.isnan(row["INST_DAYS_LATE_MEAN"])


def test_policy_flags_out_of_range_applicants(d):
    d["limits"] = {
        "amount_min": {"AMT_INCOME_TOTAL": 25_000.0, "AMT_CREDIT": 45_000.0},
        "amount_max": {"AMT_INCOME_TOTAL": 1e8, "AMT_CREDIT": 4_050_000.0},
        "ratio_p99": {"CREDIT_TO_INCOME": 13.0},
    }
    from src.applicant import policy_flags
    ok = fill(typical(d, {}), {"AMT_INCOME_TOTAL": 100_000.0, "AMT_CREDIT": 500_000.0})
    assert policy_flags(ok, d) == []
    # The case that slipped through: no income and a loan of 1 crore.
    bad = fill(typical(d, {}), {"AMT_INCOME_TOTAL": 0.0, "AMT_CREDIT": 10_000_000.0})
    flags = policy_flags(bad, d)
    assert any("Income is missing or zero" in f for f in flags)
    assert any("above the highest" in f for f in flags)
    stretched = fill(typical(d, {}), {"AMT_INCOME_TOTAL": 30_000.0, "AMT_CREDIT": 900_000.0})
    assert any("higher than 99%" in f for f in policy_flags(stretched, d))
