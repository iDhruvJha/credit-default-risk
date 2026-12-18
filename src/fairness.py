"""Check whether the final model treats groups of applicants differently.

Run from the project root, after src.score_test:
    python -m src.fairness

Gender and age are not model inputs, but other inputs can stand in for them.
This compares, on the held-out test set, how often each group is approved, how
accurate the scores are within it, and how often good customers are rejected.
"""

import json

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import DB_PATH, ROOT, TARGET
from src.cutoff import decision_summary
from src.prepare import ID
from src.score_test import PREDICTIONS_PATH
from src.select_model import SELECTED_PATH

FAIRNESS_PATH = ROOT / "reports" / "fairness.json"
AGE_BANDS = [0, 30, 40, 50, 60, 200]
AGE_LABELS = ["under 30", "30-39", "40-49", "50-59", "60 and over"]
# Groups smaller than this are left out: their rates would be mostly noise.
MIN_ROWS = 500


def add_groups(df: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    """Attach gender and age band to each scored applicant."""
    df = df.merge(people, on=ID, how="left", validate="one_to_one")
    age = -df["DAYS_BIRTH"] / 365.25
    df["age_band"] = pd.cut(age, AGE_BANDS, labels=AGE_LABELS, right=False)
    df["gender"] = df["CODE_GENDER"].map({"F": "female", "M": "male"})
    return df


def group_table(df: pd.DataFrame, group: str, p: str, cutoff: float,
                cost_ratio: float) -> pd.DataFrame:
    """Return decision and accuracy measures for each value of a group column."""
    rows = {}
    for value, g in df.groupby(group, observed=True):
        if len(g) < MIN_ROWS:
            continue
        s = decision_summary(g[TARGET], g[p], cutoff, cost_ratio)
        rows[value] = {
            "rows": len(g),
            "actual_default_rate": g[TARGET].mean(),
            "mean_predicted_risk": g[p].mean(),
            "roc_auc": roc_auc_score(g[TARGET], g[p]),
            "approved_share": s["approved_share"],
            "default_rate_if_approved": s["default_rate_if_approved"],
            "defaulters_rejected": s["defaulters_rejected"],
            "good_customers_rejected": s["good_customers_rejected"],
        }
    return pd.DataFrame(rows).T


def gaps(table: pd.DataFrame) -> dict[str, float]:
    """Largest difference between groups, plus the lowest-to-highest approval ratio."""
    return {
        "approved_share_ratio": float(
            table["approved_share"].min() / table["approved_share"].max()
        ),
        "good_customers_rejected_gap": float(np.ptp(table["good_customers_rejected"])),
        "defaulters_rejected_gap": float(np.ptp(table["defaulters_rejected"])),
        "roc_auc_gap": float(np.ptp(table["roc_auc"])),
        # Predicted minus actual default rate, worst group. Near 0 is calibrated.
        "worst_calibration_error": float(
            (table["mean_predicted_risk"] - table["actual_default_rate"]).abs().max()
        ),
    }


def main() -> None:
    selected = json.loads(SELECTED_PATH.read_text())
    cutoff, ratio = selected["cutoff"], selected["cost_ratio"]
    scored = pd.read_csv(PREDICTIONS_PATH)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        people = con.execute(
            f"SELECT {ID}, CODE_GENDER, DAYS_BIRTH FROM application_train"
        ).df()
    df = add_groups(scored, people)

    results = {"cutoff": cutoff, "cost_ratio": ratio, "groups": {}}
    for group in ("gender", "age_band"):
        results["groups"][group] = {}
        for model in ("p_lightgbm", "p_baseline"):
            table = group_table(df, group, model, cutoff, ratio)
            results["groups"][group][model] = {
                "by_group": table.astype(float).round(4).to_dict("index"),
                "gaps": gaps(table),
            }
            if model == "p_lightgbm":
                print(f"\n== {group} (LightGBM, cutoff {cutoff:.3f})")
                print(table.to_string(float_format="{:.3f}".format))
                print({k: round(v, 3) for k, v in gaps(table).items()})

    FAIRNESS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved to {FAIRNESS_PATH}")


if __name__ == "__main__":
    main()
