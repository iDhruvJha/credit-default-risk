"""Fix the final settings and approval cutoff, using the training split only.

Run from the project root, after src.tune:
    python -m src.select_model
"""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import ROOT, TARGET
from src.cutoff import (
    COST_RATIO, best_cutoff, calibration_table, cutoff_for, decision_summary,
)
from src.features import build_features
from src.prepare import SEED, load_applications, split
from src.train_lightgbm import PARAMS, fit, to_categories
from src.tune import BEST_PATH

SELECTED_PATH = ROOT / "reports" / "selected_model.json"


def out_of_fold(x, y, params):
    """Predict each row with a model that was not trained on it."""
    p, trees, scores = np.zeros(len(y)), [], []
    # Same folds as the baseline and LightGBM comparison.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fit_rows, score_rows in folds.split(x, y):
        model = fit(x.iloc[fit_rows], y.iloc[fit_rows], params)
        p[score_rows] = model.predict_proba(x.iloc[score_rows])[:, 1]
        trees.append(model.best_iteration_)
        fold = (y.iloc[score_rows], p[score_rows])
        scores.append((roc_auc_score(*fold), average_precision_score(*fold)))
    return p, trees, np.array(scores)


def main() -> None:
    train, _ = split(load_applications())
    x, y = to_categories(build_features(train)), train[TARGET]

    candidates = {
        "default": PARAMS,
        "tuned": {**PARAMS, **json.loads(BEST_PATH.read_text())},
    }
    runs = {name: out_of_fold(x, y, params) for name, params in candidates.items()}
    for name, (_, trees, scores) in runs.items():
        roc, pr = scores.mean(axis=0)
        print(f"{name:<8} ROC-AUC {roc:.4f}   PR-AUC {pr:.4f}   trees {trees}")
        print(f"         ROC-AUC by fold {scores[:, 0].round(4).tolist()}")
    chosen = max(runs, key=lambda name: runs[name][2][:, 0].mean())
    p, trees, scores = runs[chosen]

    print(f"\nUsing {chosen}. Calibration on unseen folds:")
    print(calibration_table(y, p).to_string(float_format="{:.3f}".format))

    decisions = {}
    for ratio in (5, COST_RATIO, 20):
        decisions[str(ratio)] = decision_summary(y, p, cutoff_for(ratio), ratio)
        decisions[str(ratio)]["cheapest_cutoff_found"] = best_cutoff(y, p, ratio)
        print(f"\nCost ratio {ratio}:1")
        for key, value in decisions[str(ratio)].items():
            print(f"  {key:<28}{value:.3f}")

    selected = {
        "settings": chosen,
        # The final model trains on every training row, so it cannot stop early.
        "params": {**candidates[chosen], "n_estimators": int(np.mean(trees))},
        "cost_ratio": COST_RATIO,
        "cutoff": cutoff_for(COST_RATIO),
        "cv_roc_auc": float(scores[:, 0].mean()),
        "cv_pr_auc": float(scores[:, 1].mean()),
        "cv_all": {
            name: {"roc_auc": float(s[:, 0].mean()), "pr_auc": float(s[:, 1].mean())}
            for name, (_, _, s) in runs.items()
        },
        "cv_decisions": decisions,
    }
    SELECTED_PATH.write_text(json.dumps(selected, indent=2) + "\n")
    print(f"\nSaved to {SELECTED_PATH}")


if __name__ == "__main__":
    main()
