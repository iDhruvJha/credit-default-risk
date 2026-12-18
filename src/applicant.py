"""Build model inputs for one applicant typed into the app.

The model uses 180 features; the form asks for a few. The rest come from a
typical applicant (models/app_defaults.json), so the score reflects what the
visitor entered rather than a pile of missing values.
"""

import json

import numpy as np
import pandas as pd

from src.config import ROOT
from src.features import add_ratios

DEFAULTS_PATH = ROOT / "models" / "app_defaults.json"
# Ratios and score summaries are recomputed from the entered values.
DERIVED = ["CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_ANNUITY",
           "CREDIT_TO_GOODS", "INCOME_PER_PERSON", "EXT_MEAN", "EXT_MIN", "EXT_MAX"]


def load_defaults() -> dict:
    return json.loads(DEFAULTS_PATH.read_text())


def typical(d: dict, history: dict[str, bool]) -> pd.DataFrame:
    """Return one typical applicant, in the model's column order.

    history says which record groups the applicant has: "bureau" (other
    lenders), "previous" (earlier Home Credit loans) and "card". Features of a
    group they lack are missing, as for real applicants without that record.
    Other features missing for most applicants stay missing.
    """
    group_of = {c: g for g, cols in d["history_groups"].items() for c in cols}
    row = {}
    for c in d["features"]:
        if c in group_of:
            use = history.get(group_of[c], False)
        else:
            use = d["missing_share"][c] <= 0.5
        value = d["median"].get(c, d["mode"].get(c)) if use else None
        row[c] = np.nan if value is None else value
    x = pd.DataFrame([row], columns=d["features"])
    # Text columns stay text even when empty, so the model treats them as categories.
    return x.astype({c: object for c in d["categories"]})


def link(x: pd.DataFrame, values: dict, d: dict) -> pd.DataFrame:
    """Move features related to an entered history value along with it.

    Uses the medians of real applicants whose value falls in the same bin, so
    the model sees a consistent applicant. The entered values are applied after.
    """
    for driver, spec in d.get("linked", {}).items():
        v = values.get(driver)
        if v is None or pd.isna(x[driver].iloc[0]):  # not entered, or no such history
            continue
        b = int(np.clip(np.digitize(v, spec["edges"]) - 1, 0, len(spec["medians"]) - 1))
        for c, m in (spec["medians"][b] or {}).items():
            x[c] = np.nan if m is None else m
    return x


def fill(row: pd.DataFrame, inputs: dict, d: dict | None = None) -> pd.DataFrame:
    """Put the entered values into a typical row and recompute what follows.

    inputs holds feature values, plus "years_employed" (None for no job) in
    place of DAYS_EMPLOYED and NOT_EMPLOYED. None means missing. Pass the
    defaults d to move related history features with the entered ones.
    """
    x = link(row.copy(), inputs, d) if d else row.copy()
    values = dict(inputs)
    if "years_employed" in values:
        years = values.pop("years_employed")
        x["NOT_EMPLOYED"] = int(years is None)
        x["DAYS_EMPLOYED"] = np.nan if years is None else -years * 365.25
    if values.get("FLAG_OWN_CAR") == "N":
        values["OWN_CAR_AGE"] = None
    for c, v in values.items():
        if c not in x.columns:
            raise KeyError(f"Not a model feature: {c}")
        x[c] = np.nan if v is None else v
    if {"BUREAU_COUNT", "BUREAU_ACTIVE_COUNT"} <= values.keys() and values["BUREAU_COUNT"]:
        x["BUREAU_ACTIVE_SHARE"] = values["BUREAU_ACTIVE_COUNT"] / values["BUREAU_COUNT"]
    return add_ratios(x.drop(columns=DERIVED))[row.columns]


def share_below(p: float, d: dict) -> float:
    """Return roughly what share of new applicants scored lower than p."""
    percentiles = np.asarray(d["new_applicant_risk_percentiles"])
    return float(np.interp(p, percentiles, np.linspace(0, 1, len(percentiles))))


def policy_flags(x: pd.DataFrame, d: dict) -> list[str]:
    """Return reasons to refer an applicant for manual review, if any.

    Checks run before the model, as lenders' policy rules do: the model only saw
    loans Home Credit had approved, so it cannot judge applicants outside that
    range, such as no income or a loan far larger than any in the data.
    """
    from src.predict import describe

    lim, row, flags = d["limits"], x.iloc[0], []
    for c, low in lim["amount_min"].items():
        v = row[c]
        if pd.isna(v) or v <= 0:
            flags.append(f"{describe(c)} is missing or zero.")
        elif v < low:
            flags.append(f"{describe(c)} ({v:,.0f}) is below the lowest in the data ({low:,.0f}).")
        elif v > lim["amount_max"][c]:
            flags.append(f"{describe(c)} ({v:,.0f}) is above the highest in the data "
                         f"({lim['amount_max'][c]:,.0f}).")
    for c, high in lim["ratio_p99"].items():
        if row[c] > high:
            flags.append(f"{describe(c)} is {row[c]:.2f}, higher than 99% of real "
                         f"applicants (above {high:.2f}).")
    return flags
