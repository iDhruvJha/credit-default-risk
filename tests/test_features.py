import duckdb
import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH
from src.features import HISTORY_SQL, INSTALMENTS_SQL, add_ratios, join_history


def test_instalments_combine_part_payments():
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE installments_payments AS SELECT * FROM (VALUES
                -- applicant 1: one instalment paid in two parts, the second 5 days late
                (1, 10, 1, 1, -100, -100, 50.0, 100.0),
                (1, 10, 1, 1, -100,  -95, 50.0, 100.0),
                -- and one paid 10 days early, but only half of it
                (1, 10, 1, 2,  -70,  -80, 50.0, 100.0)
            ) t(SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER,
                DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_PAYMENT, AMT_INSTALMENT)
            """
        )
        row = con.execute(INSTALMENTS_SQL).df().iloc[0]
    assert row["INST_COUNT"] == 2
    assert row["INST_LATE_SHARE"] == 0.5
    assert row["INST_DAYS_LATE_MAX"] == 5
    assert row["INST_DAYS_EARLY_MEAN"] == 5
    assert row["INST_UNDERPAID_SHARE"] == 0.5
    assert row["INST_UNPAID_RATIO"] == 0.25


def test_join_keeps_rows_in_order():
    x = pd.DataFrame({"a": [1, 2, 3]}, index=[7, 5, 9])
    history = pd.DataFrame({"h": [10.0, 30.0]}, index=[100, 300])
    joined = join_history(x, pd.Series([300, 200, 100], index=x.index), history)
    assert joined.index.tolist() == [7, 5, 9]
    assert joined["h"].fillna(-1).tolist() == [30.0, -1.0, 10.0]


def test_ratios_have_no_infinities():
    row = {
        "AMT_INCOME_TOTAL": 100.0, "AMT_CREDIT": 200.0, "AMT_ANNUITY": 0.0,
        "AMT_GOODS_PRICE": 200.0, "CNT_FAM_MEMBERS": 2.0,
        "EXT_SOURCE_1": np.nan, "EXT_SOURCE_2": 0.2, "EXT_SOURCE_3": 0.6,
    }
    x = add_ratios(pd.DataFrame([row]))
    assert x["CREDIT_TO_INCOME"].iloc[0] == 2
    assert np.isnan(x["CREDIT_TO_ANNUITY"].iloc[0])
    assert x["EXT_MEAN"].iloc[0] == pytest.approx(0.4)


@pytest.mark.skipif(not DB_PATH.exists(), reason="needs the Kaggle data")
def test_history_has_one_row_per_applicant():
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for queries in HISTORY_SQL.values():
            for sql in queries:
                rows, ids = con.execute(
                    f"SELECT count(*), count(DISTINCT SK_ID_CURR) FROM ({sql})"
                ).fetchone()
                assert rows == ids > 0
