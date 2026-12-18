"""Cross-validate LightGBM, adding feature groups one at a time.

Run from the project root (takes about 15 minutes):
    python -m src.train_lightgbm

Uses the same training rows and folds as the baseline. The held-out test set is
not scored here.
"""

import json

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import DB_PATH, ROOT, TARGET
from src.features import add_ratios, join_history, load_history
from src.prepare import ID, SEED, load_applications, make_features, split

METRICS_PATH = ROOT / "reports" / "lightgbm_metrics.json"
IMPORTANCE_PATH = ROOT / "reports" / "lightgbm_importance.csv"

PARAMS = {
    "n_estimators": 5000,  # an upper limit; early stopping picks the number
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.3,
    "reg_lambda": 10,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def to_categories(x: pd.DataFrame) -> pd.DataFrame:
    """Mark text columns as categorical, which LightGBM handles directly."""
    text = x.select_dtypes(exclude="number").columns
    return x.astype({c: "category" for c in text})


def fit(x: pd.DataFrame, y: pd.Series, params: dict = PARAMS) -> lgb.LGBMClassifier:
    """Fit on 90% of the rows, using the other 10% to decide when to stop."""
    x_fit, x_stop, y_fit, y_stop = train_test_split(
        x, y, test_size=0.1, stratify=y, random_state=SEED
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(
        x_fit,
        y_fit,
        eval_X=x_stop,
        eval_y=y_stop,
        eval_metric="auc",
        callbacks=[lgb.early_stopping(150, first_metric_only=True, verbose=False)],
    )
    return model


def evaluate(x: pd.DataFrame, y: pd.Series) -> tuple[dict, pd.Series]:
    """Return 5-fold scores and the average share of gain for each feature."""
    x = to_categories(x)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    roc, pr, trees, gains = [], [], [], []
    for fit_rows, score_rows in folds.split(x, y):
        model = fit(x.iloc[fit_rows], y.iloc[fit_rows])
        p = model.predict_proba(x.iloc[score_rows])[:, 1]
        roc.append(roc_auc_score(y.iloc[score_rows], p))
        pr.append(average_precision_score(y.iloc[score_rows], p))
        trees.append(model.best_iteration_)
        gain = model.booster_.feature_importance("gain")
        gains.append(gain / gain.sum())
    scores = {
        "features": x.shape[1],
        "roc_auc": float(np.mean(roc)),
        "roc_auc_std": float(np.std(roc)),
        "pr_auc": float(np.mean(pr)),
        "pr_auc_std": float(np.std(pr)),
        "roc_auc_folds": [float(v) for v in roc],
        "trees": trees,
    }
    return scores, pd.Series(np.mean(gains, axis=0), index=x.columns)


def main() -> None:
    train, _ = split(load_applications())
    y, ids = train[TARGET], train[ID]
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        bureau = load_history(con, "bureau")
        home_credit = load_history(con, "home_credit")

    with_age = make_features(train)
    application = with_age.drop(columns="DAYS_BIRTH")
    ratios = add_ratios(application)
    plus_bureau = join_history(ratios, ids, bureau)
    full = join_history(plus_bureau, ids, home_credit)
    stages = {
        "Application table": application,
        "+ ratios": ratios,
        "+ other lenders": plus_bureau,
        "+ Home Credit history": full,
        "Check: all features plus age": full.assign(DAYS_BIRTH=with_age["DAYS_BIRTH"]),
    }

    results = {}
    for name, x in stages.items():
        results[name], gain = evaluate(x, y)
        r = results[name]
        print(
            f"{name:<30}{r['features']:>4} features   ROC-AUC {r['roc_auc']:.4f} "
            f"(+/- {r['roc_auc_std']:.4f})   PR-AUC {r['pr_auc']:.4f}   trees {r['trees']}",
            flush=True,
        )
        if x is full:
            gain = gain.sort_values(ascending=False).rename("gain_share")
            IMPORTANCE_PATH.parent.mkdir(exist_ok=True)
            gain.to_csv(IMPORTANCE_PATH, index_label="feature", float_format="%.5f")

    METRICS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
