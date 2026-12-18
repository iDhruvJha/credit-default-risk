"""Features from the applicant's credit history, one row per applicant.

Every query groups by SK_ID_CURR and never reads TARGET. Times in the source
tables are relative to the application date, with negative meaning before it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.config import DB_PATH
from src.prepare import ID, make_features

if TYPE_CHECKING:  # imported where used, so the deployed app does not need it
    import duckdb

# Credits reported by other lenders.
BUREAU_SQL = """
WITH months AS (
    SELECT SK_ID_BUREAU,
           avg((STATUS IN ('1', '2', '3', '4', '5'))::INT) AS late_share
    FROM bureau_balance
    GROUP BY SK_ID_BUREAU
)
SELECT b.SK_ID_CURR,
       count(*)                                           AS BUREAU_COUNT,
       count(*) FILTER (WHERE CREDIT_ACTIVE = 'Active')   AS BUREAU_ACTIVE_COUNT,
       avg((CREDIT_ACTIVE = 'Active')::INT)               AS BUREAU_ACTIVE_SHARE,
       max(DAYS_CREDIT)                                   AS BUREAU_NEWEST_DAYS,
       min(DAYS_CREDIT)                                   AS BUREAU_OLDEST_DAYS,
       avg(DAYS_CREDIT)                                   AS BUREAU_MEAN_DAYS,
       count(*) FILTER (WHERE DAYS_CREDIT >= -365)        AS BUREAU_COUNT_LAST_YEAR,
       max(DAYS_CREDIT_ENDDATE) FILTER (WHERE CREDIT_ACTIVE = 'Active')
                                                          AS BUREAU_ACTIVE_MAX_ENDDATE,
       sum(AMT_CREDIT_SUM)                                AS BUREAU_CREDIT_SUM,
       sum(AMT_CREDIT_SUM_DEBT)                           AS BUREAU_DEBT_SUM,
       sum(AMT_CREDIT_SUM_DEBT) / nullif(sum(AMT_CREDIT_SUM), 0)
                                                          AS BUREAU_DEBT_RATIO,
       sum(AMT_CREDIT_SUM_OVERDUE)                        AS BUREAU_OVERDUE_SUM,
       max(AMT_CREDIT_MAX_OVERDUE)                        AS BUREAU_MAX_OVERDUE,
       max(CREDIT_DAY_OVERDUE)                            AS BUREAU_MAX_DAYS_OVERDUE,
       sum(CNT_CREDIT_PROLONG)                            AS BUREAU_PROLONGED,
       avg((CREDIT_TYPE = 'Credit card')::INT)            AS BUREAU_CARD_SHARE,
       avg((CREDIT_TYPE = 'Microloan')::INT)              AS BUREAU_MICROLOAN_SHARE,
       avg(months.late_share)                             AS BUREAU_LATE_MONTH_SHARE
FROM bureau b
LEFT JOIN months USING (SK_ID_BUREAU)
GROUP BY b.SK_ID_CURR
"""

# Earlier applications to Home Credit.
PREVIOUS_SQL = """
SELECT SK_ID_CURR,
       count(*)                                                AS PREV_COUNT,
       avg((NAME_CONTRACT_STATUS = 'Approved')::INT)           AS PREV_APPROVED_SHARE,
       avg((NAME_CONTRACT_STATUS = 'Refused')::INT)            AS PREV_REFUSED_SHARE,
       count(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Refused' AND DAYS_DECISION >= -365)
                                                               AS PREV_REFUSED_LAST_YEAR,
       max(DAYS_DECISION)                                      AS PREV_NEWEST_DAYS,
       min(DAYS_DECISION)                                      AS PREV_OLDEST_DAYS,
       avg(AMT_CREDIT)                                         AS PREV_CREDIT_MEAN,
       avg(AMT_ANNUITY)                                        AS PREV_ANNUITY_MEAN,
       avg(AMT_APPLICATION / nullif(AMT_CREDIT, 0))            AS PREV_ASKED_TO_GIVEN,
       avg(AMT_DOWN_PAYMENT / nullif(AMT_CREDIT, 0))           AS PREV_DOWN_PAYMENT_RATIO,
       avg(CNT_PAYMENT)                                        AS PREV_TERM_MEAN,
       avg((NAME_YIELD_GROUP = 'high')::INT)                   AS PREV_HIGH_RATE_SHARE,
       avg((NAME_CONTRACT_TYPE = 'Revolving loans')::INT)      AS PREV_REVOLVING_SHARE
FROM previous_application
GROUP BY SK_ID_CURR
"""

# Repayments. One instalment can be paid in parts, so combine those rows first.
INSTALMENTS_SQL = """
WITH instalment AS (
    SELECT SK_ID_CURR,
           DAYS_INSTALMENT                                     AS due,
           max(DAYS_ENTRY_PAYMENT) - DAYS_INSTALMENT           AS days_late,
           coalesce(sum(AMT_PAYMENT), 0)                       AS paid,
           max(AMT_INSTALMENT)                                 AS owed
    FROM installments_payments
    GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION,
             NUM_INSTALMENT_NUMBER, DAYS_INSTALMENT
)
SELECT SK_ID_CURR,
       count(*)                                                AS INST_COUNT,
       avg((days_late > 0)::INT)                               AS INST_LATE_SHARE,
       avg((days_late > 0)::INT) FILTER (WHERE due >= -365)    AS INST_LATE_SHARE_LAST_YEAR,
       avg(greatest(days_late, 0))                             AS INST_DAYS_LATE_MEAN,
       max(greatest(days_late, 0))                             AS INST_DAYS_LATE_MAX,
       avg(greatest(-days_late, 0))                            AS INST_DAYS_EARLY_MEAN,
       avg((paid < owed - 0.01)::INT)                          AS INST_UNDERPAID_SHARE,
       sum(greatest(owed - paid, 0)) / nullif(sum(owed), 0)    AS INST_UNPAID_RATIO,
       sum(paid)                                               AS INST_PAID_SUM,
       max(due)                                                AS INST_NEWEST_DAYS
FROM instalment
GROUP BY SK_ID_CURR
"""

# Monthly snapshots of point-of-sale and cash loans.
POS_SQL = """
SELECT SK_ID_CURR,
       count(*)                                                AS POS_MONTHS,
       avg((SK_DPD > 0)::INT)                                  AS POS_OVERDUE_SHARE,
       max(SK_DPD_DEF)                                         AS POS_MAX_DPD_DEF,
       avg(CNT_INSTALMENT)                                     AS POS_TERM_MEAN,
       arg_max(CNT_INSTALMENT_FUTURE, MONTHS_BALANCE)          AS POS_INSTALMENTS_LEFT
FROM (SELECT * FROM POS_CASH_balance ORDER BY SK_ID_CURR, MONTHS_BALANCE, SK_ID_PREV)
GROUP BY SK_ID_CURR
"""

# Monthly snapshots of Home Credit cards.
CARD_SQL = """
SELECT SK_ID_CURR,
       count(*)                                                AS CARD_MONTHS,
       avg(AMT_BALANCE)                                        AS CARD_BALANCE_MEAN,
       avg(AMT_BALANCE / nullif(AMT_CREDIT_LIMIT_ACTUAL, 0))   AS CARD_USE_MEAN,
       max(AMT_BALANCE / nullif(AMT_CREDIT_LIMIT_ACTUAL, 0))   AS CARD_USE_MAX,
       avg(AMT_BALANCE / nullif(AMT_CREDIT_LIMIT_ACTUAL, 0))
           FILTER (WHERE MONTHS_BALANCE >= -6)                 AS CARD_USE_LAST_6M,
       avg(CNT_DRAWINGS_ATM_CURRENT)                           AS CARD_ATM_DRAWINGS_MEAN,
       avg((SK_DPD > 0)::INT)                                  AS CARD_OVERDUE_SHARE
FROM credit_card_balance
GROUP BY SK_ID_CURR
"""

HISTORY_SQL = {
    "bureau": [BUREAU_SQL],
    "home_credit": [PREVIOUS_SQL, INSTALMENTS_SQL, POS_SQL, CARD_SQL],
}


def add_ratios(x: pd.DataFrame) -> pd.DataFrame:
    """Add affordability ratios and summaries of the external scores."""
    x = x.copy()
    income = x["AMT_INCOME_TOTAL"]
    x["CREDIT_TO_INCOME"] = x["AMT_CREDIT"] / income
    x["ANNUITY_TO_INCOME"] = x["AMT_ANNUITY"] / income
    x["CREDIT_TO_ANNUITY"] = x["AMT_CREDIT"] / x["AMT_ANNUITY"]
    x["CREDIT_TO_GOODS"] = x["AMT_CREDIT"] / x["AMT_GOODS_PRICE"]
    x["INCOME_PER_PERSON"] = income / x["CNT_FAM_MEMBERS"]
    scores = x[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    x["EXT_MEAN"] = scores.mean(axis=1)
    x["EXT_MIN"] = scores.min(axis=1)
    x["EXT_MAX"] = scores.max(axis=1)
    return x.replace([np.inf, -np.inf], np.nan)


def load_history(con: duckdb.DuckDBPyConnection, group: str) -> pd.DataFrame:
    """Return one group of history features, indexed by applicant."""
    frames = [con.execute(sql).df().set_index(ID) for sql in HISTORY_SQL[group]]
    return pd.concat(frames, axis=1).astype(float)


def join_history(x: pd.DataFrame, ids: pd.Series, history: pd.DataFrame) -> pd.DataFrame:
    """Attach history to x by applicant. No history becomes missing values."""
    matched = history.reindex(ids.to_numpy())
    matched.index = x.index
    return pd.concat([x, matched], axis=1)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the full feature set for the final model, which leaves out age."""
    import duckdb

    x = add_ratios(make_features(df).drop(columns="DAYS_BIRTH"))
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for group in HISTORY_SQL:
            x = join_history(x, df[ID], load_history(con, group))
    return x
