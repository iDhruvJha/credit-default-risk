"""Write the summary figures the deployed app needs, so it runs without the data.

Run from the project root, after src.score_test:
    python -m src.export_app

Writes models/app_defaults.json: a typical value for every feature (median or
most common category, from the training split), how often each is missing, the
categories the model knows, and percentiles of predicted risk among Kaggle's
unlabelled new applicants.
These are summaries only; no applicant's record leaves the machine.
"""

import json

import duckdb
import numpy as np

from src.config import DB_PATH, ROOT
from src.features import build_features
from src.predict import load_model, model_inputs
from src.prepare import ID, load_applications, split

DEFAULTS_PATH = ROOT / "models" / "app_defaults.json"

# Feature groups that are missing, not typical, for applicants without that history.
HISTORY_GROUPS = {
    "bureau": "BUREAU_",
    "previous": ("PREV_", "INST_", "POS_"),
    "card": "CARD_",
}

# Form input -> (bin edges, the related features it should move with it).
# Setting one feature alone gives the model a contradictory applicant (say, often
# late but never any days late), so the related features take the medians of
# real applicants whose input falls in the same bin.
LINKED = {
    "INST_LATE_SHARE_LAST_YEAR": ([0, 1e-9, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1 + 1e-9], "INST_"),
    "PREV_REFUSED_SHARE": ([0, 1e-9, 0.1, 0.25, 0.4, 0.6, 0.8, 1 + 1e-9], "PREV_"),
    "BUREAU_DEBT_RATIO": ([0, 1e-9, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1 + 1e-9], "BUREAU_"),
    "CARD_USE_MEAN": ([0, 1e-9, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1 + 1e-9], "CARD_"),
}
MIN_BIN_ROWS = 200

# Amounts checked against the training range, and affordability ratios checked
# against what 99% of applicants had. Outside them the model has no experience.
AMOUNTS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
RATIOS = ["CREDIT_TO_INCOME", "ANNUITY_TO_INCOME"]


def limits(x) -> dict:
    """Ranges the app's policy checks compare an applicant against."""
    return {
        "amount_min": {c: float(x[c].min()) for c in AMOUNTS},
        "amount_max": {c: float(x[c].max()) for c in AMOUNTS},
        "ratio_p99": {c: float(x[c].quantile(0.99)) for c in RATIOS},
    }


def linked_medians(x) -> dict:
    """For each linked input, the related features' medians in each bin."""
    out = {}
    for driver, (edges, prefix) in LINKED.items():
        cols = [c for c in x.columns if c.startswith(prefix)]
        bins = np.digitize(x[driver], edges) - 1  # NaN lands past the last bin
        medians = []
        for b in range(len(edges) - 1):
            rows = x.loc[bins == b, cols]
            medians.append(
                None if len(rows) < MIN_BIN_ROWS
                else {c: (None if np.isnan(v) else float(v)) for c, v in rows.median().items()}
            )
        out[driver] = {"edges": edges, "medians": medians}
    return out


def typical_values(x) -> tuple[dict, dict]:
    """Return (median of each numeric feature, most common value of each text one)."""
    numeric = x.select_dtypes("number")
    text = x.select_dtypes(exclude="number")
    medians = {c: (None if np.isnan(v) else float(v)) for c, v in numeric.median().items()}
    modes = {c: str(text[c].mode().iloc[0]) for c in text.columns}
    return medians, modes


def main() -> None:
    model, cutoff = load_model()
    train, _ = split(load_applications())
    x = build_features(train)
    medians, modes = typical_values(x)
    categories = {
        c: sorted(x[c].dropna().astype(str).unique().tolist()) for c in modes
    }

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        new = con.execute(f"SELECT * FROM application_test ORDER BY {ID}").df()
    p = model.predict(model_inputs(model, build_features(new)))

    out = {
        "features": model.feature_name(),
        "cutoff": cutoff,
        "median": medians,
        "mode": modes,
        # Where most applicants have no value, missing is the typical value.
        "missing_share": x.isna().mean().round(4).to_dict(),
        "categories": categories,
        "history_groups": {
            group: [c for c in model.feature_name() if c.startswith(prefix)]
            for group, prefix in HISTORY_GROUPS.items()
        },
        "linked": linked_medians(x),
        "limits": limits(x),
        "new_applicant_risk_percentiles": np.percentile(p, np.arange(101)).tolist(),
        "new_applicants_approved_share": float((p < cutoff).mean()),
    }
    DEFAULTS_PATH.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Saved {DEFAULTS_PATH} ({DEFAULTS_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
