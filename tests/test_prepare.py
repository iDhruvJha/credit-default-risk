import numpy as np
import pandas as pd

from src.prepare import make_features, split
from src.train_baseline import build_model


def sample(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "SK_ID_CURR": range(n),
            "TARGET": [1 if i % 10 == 0 else 0 for i in range(n)],
            "CODE_GENDER": ["F", "M"] * (n // 2),
            "DAYS_EMPLOYED": [365243, -100, -200, -300] * (n // 4),
            "AMT_CREDIT": rng.uniform(1e4, 1e6, n),
            "EXT_SOURCE_2": [np.nan, 0.2, 0.5, 0.8] * (n // 4),
            "NAME_INCOME_TYPE": ["Pensioner", "Working", None, "Working"] * (n // 4),
            "EMERGENCY": pd.array([True, False, None, False] * (n // 4), "boolean"),
        }
    )


def test_features_are_clean():
    x = make_features(sample())
    assert not {"SK_ID_CURR", "TARGET", "CODE_GENDER"} & set(x.columns)
    assert x["NOT_EMPLOYED"].tolist()[:4] == [1, 0, 0, 0]
    assert np.isnan(x["DAYS_EMPLOYED"].iloc[0])
    assert x["DAYS_EMPLOYED"].iloc[1] == -100
    assert x["NAME_INCOME_TYPE"].isna().sum() == 100
    assert x["EMERGENCY"].iloc[0] == "True"
    assert x["EMERGENCY"].isna().sum() == 100


def test_split_is_repeatable_disjoint_and_stratified():
    train, test = split(sample())
    again, _ = split(sample())
    assert train["SK_ID_CURR"].tolist() == again["SK_ID_CURR"].tolist()
    assert not set(train["SK_ID_CURR"]) & set(test["SK_ID_CURR"])
    assert train["TARGET"].mean() == test["TARGET"].mean() == 0.1


def test_model_handles_missing_and_unseen_values():
    df = sample()
    x = make_features(df)
    model = build_model(x).fit(x, df["TARGET"])
    new = x.head(3).copy()
    new["NAME_INCOME_TYPE"] = "Never seen before"
    probabilities = model.predict_proba(new)[:, 1]
    assert np.all((probabilities > 0) & (probabilities < 1))
