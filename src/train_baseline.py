"""Cross-validate a logistic regression baseline on the training split.

Run from the project root:
    python -m src.train_baseline

The held-out test set is not scored here. It is kept for the final model.
"""

import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import ROOT, TARGET
from src.prepare import SEED, load_applications, make_features, split

METRICS_PATH = ROOT / "reports" / "baseline_metrics.json"


def build_model(x: pd.DataFrame) -> Pipeline:
    """Preprocessing plus logistic regression, for the columns in x."""
    numeric = x.select_dtypes("number").columns
    # Money columns are heavily skewed, so compress them with a log.
    money = [c for c in numeric if c.startswith("AMT_") and "REQ" not in c]
    other = [c for c in numeric if c not in money]
    categorical = [c for c in x.columns if c not in numeric]

    def impute_and_scale():
        return [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]

    preprocess = make_column_transformer(
        (make_pipeline(FunctionTransformer(np.log1p), *impute_and_scale()), money),
        (make_pipeline(*impute_and_scale()), other),
        (
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=100,
                sparse_output=False,
            ),
            categorical,
        ),
    )
    return make_pipeline(preprocess, LogisticRegression(alpha=10, max_iter=2000))


def evaluate(x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Return the mean and spread of 5-fold cross-validated scores."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(
        build_model(x),
        x,
        y,
        cv=folds,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        error_score="raise",
    )
    return {
        "roc_auc": float(scores["test_roc_auc"].mean()),
        "roc_auc_std": float(scores["test_roc_auc"].std()),
        "pr_auc": float(scores["test_pr_auc"].mean()),
        "pr_auc_std": float(scores["test_pr_auc"].std()),
    }


def main() -> None:
    train, test = split(load_applications())
    x, y = make_features(train), train[TARGET]
    print(f"Training rows: {len(train):,}. Held-out test rows: {len(test):,}")

    same_score = np.zeros(len(y))
    results = {
        "No-skill reference": {
            "roc_auc": float(roc_auc_score(y, same_score)),
            "pr_auc": float(average_precision_score(y, same_score)),
        },
        "Logistic regression": evaluate(x, y),
        "Logistic regression, no age": evaluate(x.drop(columns="DAYS_BIRTH"), y),
    }
    for name, r in results.items():
        print(f"{name:<30} ROC-AUC {r['roc_auc']:.4f}   PR-AUC {r['pr_auc']:.4f}")

    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
