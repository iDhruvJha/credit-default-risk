"""Score applicants with the saved final model and explain each score.

Used by src.explain and the app. Needs models/lightgbm.txt from src.score_test.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ROOT
from src.features import build_features

MODEL_PATH = ROOT / "models" / "lightgbm.txt"
SELECTED_PATH = ROOT / "reports" / "selected_model.json"

# Plain descriptions of the features this project adds. The deployed app has no
# copy of the Kaggle column file, so the main raw columns are described here too.
DESCRIPTIONS = {
    "NOT_EMPLOYED": "Has no job (mostly pensioners)",
    "CREDIT_TO_INCOME": "Loan amount divided by income",
    "ANNUITY_TO_INCOME": "Regular repayment (annuity) divided by income",
    "CREDIT_TO_ANNUITY": "Loan amount divided by regular repayment (a proxy for loan length)",
    "CREDIT_TO_GOODS": "Loan amount divided by price of the goods",
    "INCOME_PER_PERSON": "Income per family member",
    "EXT_MEAN": "Average of the three external credit scores",
    "EXT_MIN": "Lowest of the three external credit scores",
    "EXT_MAX": "Highest of the three external credit scores",
    "BUREAU_COUNT": "Credits with other lenders",
    "BUREAU_ACTIVE_COUNT": "Open credits with other lenders",
    "BUREAU_ACTIVE_SHARE": "Share of credits with other lenders still open",
    "BUREAU_NEWEST_DAYS": "Days since the newest credit with another lender",
    "BUREAU_OLDEST_DAYS": "Days since the oldest credit with another lender",
    "BUREAU_MEAN_DAYS": "Average age of credits with other lenders, in days",
    "BUREAU_COUNT_LAST_YEAR": "Credits with other lenders opened in the last year",
    "BUREAU_ACTIVE_MAX_ENDDATE": "Days until the last open credit with another lender ends",
    "BUREAU_CREDIT_SUM": "Total borrowed from other lenders",
    "BUREAU_DEBT_SUM": "Total still owed to other lenders",
    "BUREAU_DEBT_RATIO": "Share of credit from other lenders still owed",
    "BUREAU_OVERDUE_SUM": "Amount overdue with other lenders",
    "BUREAU_MAX_OVERDUE": "Largest amount ever overdue with other lenders",
    "BUREAU_MAX_DAYS_OVERDUE": "Most days currently overdue with other lenders",
    "BUREAU_PROLONGED": "Times credits with other lenders were extended",
    "BUREAU_CARD_SHARE": "Share of credits with other lenders that are cards",
    "BUREAU_MICROLOAN_SHARE": "Share of credits with other lenders that are microloans",
    "BUREAU_LATE_MONTH_SHARE": "Share of months late with other lenders",
    "PREV_COUNT": "Earlier applications to Home Credit",
    "PREV_APPROVED_SHARE": "Share of earlier applications approved",
    "PREV_REFUSED_SHARE": "Share of earlier applications refused",
    "PREV_REFUSED_LAST_YEAR": "Applications refused in the last year",
    "PREV_NEWEST_DAYS": "Days since the last earlier application",
    "PREV_OLDEST_DAYS": "Days since the first earlier application",
    "PREV_CREDIT_MEAN": "Average size of earlier loans",
    "PREV_ANNUITY_MEAN": "Average repayment on earlier loans",
    "PREV_ASKED_TO_GIVEN": "Amount asked for divided by amount given, earlier loans",
    "PREV_DOWN_PAYMENT_RATIO": "Down payment share on earlier loans",
    "PREV_TERM_MEAN": "Average term of earlier loans, in payments",
    "PREV_HIGH_RATE_SHARE": "Share of earlier loans at a high interest rate",
    "PREV_REVOLVING_SHARE": "Share of earlier loans that were revolving",
    "INST_COUNT": "Instalments due on earlier Home Credit loans",
    "INST_LATE_SHARE": "Share of instalments paid late",
    "INST_LATE_SHARE_LAST_YEAR": "Share of instalments paid late in the last year",
    "INST_DAYS_LATE_MEAN": "Average days late per instalment",
    "INST_DAYS_LATE_MAX": "Most days late on one instalment",
    "INST_DAYS_EARLY_MEAN": "Average days early per instalment",
    "INST_UNDERPAID_SHARE": "Share of instalments not paid in full",
    "INST_UNPAID_RATIO": "Share of the amount due left unpaid",
    "INST_PAID_SUM": "Total repaid on earlier Home Credit loans",
    "INST_NEWEST_DAYS": "Days since the last instalment was due",
    "POS_MONTHS": "Months of shop and cash loan history",
    "POS_OVERDUE_SHARE": "Share of months overdue on shop and cash loans",
    "POS_MAX_DPD_DEF": "Most days overdue on shop and cash loans (above tolerance)",
    "POS_TERM_MEAN": "Average term of shop and cash loans",
    "POS_INSTALMENTS_LEFT": "Instalments left on the latest shop or cash loan",
    "CARD_MONTHS": "Months of Home Credit card history",
    "CARD_BALANCE_MEAN": "Average card balance",
    "CARD_USE_MEAN": "Average share of card limit used",
    "CARD_USE_MAX": "Highest share of card limit used",
    "CARD_USE_LAST_6M": "Share of card limit used, last 6 months",
    "CARD_ATM_DRAWINGS_MEAN": "Average cash withdrawals per month",
    "CARD_OVERDUE_SHARE": "Share of card months overdue",
    # Raw application columns, in our own words.
    "AMT_INCOME_TOTAL": "Income",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Regular repayment (annuity)",
    "AMT_GOODS_PRICE": "Price of the goods the loan is for",
    "NAME_CONTRACT_TYPE": "Cash loan or revolving credit",
    "EXT_SOURCE_1": "External credit score 1",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
    "DAYS_EMPLOYED": "Days in current job (negative: before the application)",
    "ORGANIZATION_TYPE": "Type of employer",
    "OCCUPATION_TYPE": "Occupation",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_FAMILY_STATUS": "Family status",
    "NAME_INCOME_TYPE": "Source of income",
    "NAME_HOUSING_TYPE": "Housing situation",
    "CNT_CHILDREN": "Number of children",
    "CNT_FAM_MEMBERS": "Family members",
    "FLAG_OWN_CAR": "Owns a car",
    "OWN_CAR_AGE": "Age of car, in years",
    "FLAG_OWN_REALTY": "Owns a home",
    "REGION_POPULATION_RELATIVE": "Population density of home region",
    "REGION_RATING_CLIENT": "Home region rating (1 best, 3 worst)",
    "REGION_RATING_CLIENT_W_CITY": "Home region and city rating (1 best, 3 worst)",
    "DAYS_ID_PUBLISH": "Days since ID document was issued (negative)",
    "DAYS_REGISTRATION": "Days since registration was changed (negative)",
    "DAYS_LAST_PHONE_CHANGE": "Days since phone number changed (negative)",
    "FLAG_DOCUMENT_3": "Provided document 3",
    "FLAG_WORK_PHONE": "Gave a work phone",
    "FLAG_PHONE": "Gave a home phone",
    "WEEKDAY_APPR_PROCESS_START": "Weekday of application",
    "HOUR_APPR_PROCESS_START": "Hour of application",
    "DEF_30_CNT_SOCIAL_CIRCLE": "People around the applicant 30+ days overdue",
    "DEF_60_CNT_SOCIAL_CIRCLE": "People around the applicant 60+ days overdue",
    "OBS_30_CNT_SOCIAL_CIRCLE": "People around the applicant with credit records",
    "AMT_REQ_CREDIT_BUREAU_QRT": "Credit bureau enquiries in the last 3 months",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Credit bureau enquiries in the last year",
    "REG_CITY_NOT_LIVE_CITY": "Lives in a different city from the registered one",
}


def describe(feature: str) -> str:
    """Return a short plain description of a feature, or a readable name."""
    if feature in DESCRIPTIONS:
        return DESCRIPTIONS[feature]
    return feature.replace("_", " ").capitalize()


def load_model() -> tuple[lgb.Booster, float]:
    """Return the final model and its approval cutoff."""
    cutoff = json.loads(SELECTED_PATH.read_text())["cutoff"]
    return lgb.Booster(model_file=str(MODEL_PATH)), cutoff


def model_inputs(model: lgb.Booster, x: pd.DataFrame) -> pd.DataFrame:
    """Order columns as in training and mark text columns as categorical.

    The model file stores the training categories, and LightGBM maps these
    columns onto them, so values unseen in training count as missing.
    """
    x = x[model.feature_name()].copy()
    text = x.select_dtypes(exclude="number").columns
    return x.astype({c: "category" for c in text})


def score(model: lgb.Booster, applications: pd.DataFrame) -> pd.Series:
    """Return the predicted risk of repayment difficulties for raw applications."""
    x = model_inputs(model, build_features(applications))
    return pd.Series(model.predict(x), index=applications.index)


def contributions(model: lgb.Booster, x: pd.DataFrame) -> pd.DataFrame:
    """Return each feature's push on each score, in log-odds (SHAP values).

    The columns plus "BASE" add up to the log-odds of the predicted risk.
    """
    x = model_inputs(model, x)
    values = model.predict(x, pred_contrib=True)
    return pd.DataFrame(values, index=x.index, columns=[*x.columns, "BASE"])


def reasons(contrib: pd.Series, x: pd.Series, top: int = 5) -> pd.DataFrame:
    """Return the features that raised and lowered one applicant's risk most."""
    c = contrib.drop("BASE")
    picked = pd.concat([c.nlargest(top), c.nsmallest(top)])
    picked = picked[picked != 0]
    return pd.DataFrame(
        {
            "feature": picked.index,
            "description": [describe(f) for f in picked.index],
            "value": [x[f] for f in picked.index],
            "effect": picked.to_numpy(),
            "direction": np.where(picked > 0, "raises risk", "lowers risk"),
        }
    )
