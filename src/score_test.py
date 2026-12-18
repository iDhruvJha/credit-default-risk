"""Train the final model and score it once on the held-out test set.

Run from the project root, after src.select_model:
    python -m src.score_test

Refuses to run twice: choosing between models by their test score would make
that score too optimistic.
"""

import json
import sys

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import ROOT, TARGET
from src.cutoff import calibration_table, decision_summary
from src.features import build_features
from src.prepare import ID, SEED, load_applications, make_features, split
from src.select_model import SELECTED_PATH
from src.train_baseline import build_model
from src.train_lightgbm import to_categories

TEST_PATH = ROOT / "reports" / "test_metrics.json"
MODEL_PATH = ROOT / "models" / "lightgbm.txt"
# Per-applicant scores, for the fairness check. Derived from Kaggle data, so kept
# out of git with the rest of data/processed.
PREDICTIONS_PATH = ROOT / "data" / "processed" / "test_predictions.csv"


def bootstrap(y, p_model, p_baseline, rounds: int = 1000) -> dict[str, list[float]]:
    """Return 95% intervals for the model's ROC-AUC and its lead over the baseline."""
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    model, lead = [], []
    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        a = roc_auc_score(y[rows], p_model[rows])
        model.append(a)
        lead.append(a - roc_auc_score(y[rows], p_baseline[rows]))
    return {
        "roc_auc": np.percentile(model, [2.5, 97.5]).tolist(),
        "lead_over_baseline": np.percentile(lead, [2.5, 97.5]).tolist(),
    }


def main() -> int:
    if TEST_PATH.exists():
        print(f"The test set was already scored. See {TEST_PATH}")
        return 1

    selected = json.loads(SELECTED_PATH.read_text())
    train, test = split(load_applications())
    y_train, y_test = train[TARGET], test[TARGET]

    x_train = to_categories(build_features(train))
    x_test = build_features(test)
    # Give the test columns exactly the training types and categories.
    x_test = x_test[x_train.columns].astype(x_train.dtypes.to_dict())
    model = lgb.LGBMClassifier(**selected["params"]).fit(x_train, y_train)
    p = model.predict_proba(x_test)[:, 1]

    b_train = make_features(train).drop(columns="DAYS_BIRTH")
    b_test = make_features(test).drop(columns="DAYS_BIRTH")
    baseline = build_model(b_train).fit(b_train, y_train)
    p_baseline = baseline.predict_proba(b_test)[:, 1]

    results = {
        "test_rows": len(test),
        "lightgbm": {
            "roc_auc": float(roc_auc_score(y_test, p)),
            "pr_auc": float(average_precision_score(y_test, p)),
            "brier": float(brier_score_loss(y_test, p)),
        },
        "logistic_regression_no_age": {
            "roc_auc": float(roc_auc_score(y_test, p_baseline)),
            "pr_auc": float(average_precision_score(y_test, p_baseline)),
            "brier": float(brier_score_loss(y_test, p_baseline)),
        },
        "interval_95": bootstrap(y_test, p, p_baseline),
        "cost_ratio": selected["cost_ratio"],
        "decisions": decision_summary(
            y_test, p, selected["cutoff"], selected["cost_ratio"]
        ),
        "calibration": calibration_table(y_test, p).round(4).to_dict("list"),
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.booster_.save_model(MODEL_PATH)
    test[[ID, TARGET]].assign(
        p_lightgbm=p, p_baseline=p_baseline
    ).to_csv(PREDICTIONS_PATH, index=False)
    TEST_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
