import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.predict import contributions, describe, model_inputs, reasons


@pytest.fixture
def model():
    rng = np.random.default_rng(0)
    n = 2000
    x = pd.DataFrame({
        "AMT_INCOME_TOTAL": rng.normal(size=n),
        "CITY": pd.Categorical(rng.choice(["a", "b"], n)),
    })
    y = ((x["AMT_INCOME_TOTAL"] + (x["CITY"] == "b")) > 0.5).astype(int)
    return lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(x, y).booster_


def test_inputs_follow_training_columns_and_categories(model):
    # Columns out of order, text not yet categorical, and an unseen city.
    raw = pd.DataFrame({"CITY": ["b", "zzz"], "AMT_INCOME_TOTAL": [1.0, 1.0],
                        "EXTRA": [0, 0]})
    x = model_inputs(model, raw)
    assert x.columns.tolist() == ["AMT_INCOME_TOTAL", "CITY"]
    assert str(x["CITY"].dtype) == "category"
    p = model.predict(x)
    missing = model.predict(x.assign(CITY=pd.Categorical([np.nan, np.nan])))
    assert p[1] == pytest.approx(missing[1])  # unseen counts as missing


def test_contributions_add_up_to_score(model):
    raw = pd.DataFrame({"AMT_INCOME_TOTAL": [-1.0, 2.0], "CITY": ["a", "b"]})
    c = contributions(model, raw)
    log_odds = np.log(model.predict(model_inputs(model, raw)) /
                      (1 - model.predict(model_inputs(model, raw))))
    assert np.allclose(c.sum(axis=1), log_odds)
    r = reasons(c.iloc[1], raw.iloc[1], top=1)
    assert set(r["direction"]) <= {"raises risk", "lowers risk"}
    assert (r["effect"] != 0).all()


def test_descriptions():
    assert describe("EXT_MEAN").startswith("Average of the three")
    assert describe("NOT_A_COLUMN") == "Not a column"
