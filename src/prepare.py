"""Load, clean and split the applications. Shared by the notebook and models."""

import numpy as np
import pandas as pd

from src.config import DB_PATH, TARGET

# duckdb and scikit-learn are imported where they are used, so the deployed app,
# which needs neither, starts faster and installs less.

ID = "SK_ID_CURR"
SEED = 42
TEST_SIZE = 0.2

# Placeholder in DAYS_EMPLOYED for people without a job, mostly pensioners.
NOT_EMPLOYED_DAYS = 365_243

# Not used as a model input: lending on gender is restricted in many countries.
# It is still available in the raw data for checking fairness.
EXCLUDED = ["CODE_GENDER"]


def load_applications() -> pd.DataFrame:
    """Read the labelled applications in a fixed order, so splits repeat."""
    import duckdb

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return con.execute(f"SELECT * FROM application_train ORDER BY {ID}").df()


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) with the same default rate in each.

    The test part is for the final evaluation only. Do not explore or tune on it.
    """
    from sklearn.model_selection import train_test_split

    return train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw applications into model inputs.

    Uses only fixed, row-by-row rules. Anything learned from the data, such as
    medians, belongs in the model pipeline so it is fitted on training rows only.
    """
    x = df.drop(columns=[ID, TARGET, *EXCLUDED], errors="ignore").copy()

    not_employed = x["DAYS_EMPLOYED"] == NOT_EMPLOYED_DAYS
    x["NOT_EMPLOYED"] = not_employed.astype(int)
    x["DAYS_EMPLOYED"] = x["DAYS_EMPLOYED"].astype(float).mask(not_employed)

    # Text and yes/no columns become plain strings, with NaN for missing.
    for col in x.select_dtypes(exclude="number").columns:
        values = x[col].astype(object)
        x[col] = values.where(values.isna(), values.astype(str)).where(
            values.notna(), np.nan
        )
    return x
