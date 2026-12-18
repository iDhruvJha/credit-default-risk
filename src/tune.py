"""Search for better LightGBM settings with Optuna, on the training split only.

Run from the project root (takes a while; rerun to resume if interrupted):
    python -m src.tune
"""

import json

import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import ROOT, TARGET
from src.features import build_features
from src.prepare import SEED, load_applications, split
from src.train_lightgbm import PARAMS, fit, to_categories

N_TRIALS = 30
# A faster learning rate keeps the search affordable. The final model goes back
# to the slower rate in PARAMS.
SEARCH_RATE = 0.06
STORAGE = f"sqlite:///{(ROOT / 'data' / 'processed' / 'tuning.db').as_posix()}"
BEST_PATH = ROOT / "reports" / "best_params.json"


def suggest(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.05, 0.6, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.001, 20, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 100, log=True),
        "cat_smooth": trial.suggest_float("cat_smooth", 5, 200, log=True),
    }


def main() -> None:
    train, _ = split(load_applications())
    x, y = to_categories(build_features(train)), train[TARGET]
    # Different folds from the ones used to report scores.
    folds = list(
        StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1).split(x, y)
    )

    def objective(trial: optuna.Trial) -> float:
        params = {**PARAMS, "learning_rate": SEARCH_RATE, **suggest(trial)}
        total = 0.0
        for i, (fit_rows, score_rows) in enumerate(folds):
            model = fit(x.iloc[fit_rows], y.iloc[fit_rows], params)
            p = model.predict_proba(x.iloc[score_rows])[:, 1]
            total += roc_auc_score(y.iloc[score_rows], p)
            trial.report(total / (i + 1), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return total / len(folds)

    study = optuna.create_study(
        study_name="lightgbm",
        storage=STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    if not study.trials:
        # Start from the current settings, so the search has to beat them.
        study.enqueue_trial(
            {
                **{k: PARAMS[k] for k in ("num_leaves", "min_child_samples",
                                          "colsample_bytree", "subsample", "reg_lambda")},
                "reg_alpha": 0.001,
                "cat_smooth": 10,
            }
        )
    done = sum(t.state.is_finished() for t in study.trials)
    study.optimize(objective, n_trials=max(0, N_TRIALS - done))

    print(f"Starting settings: {study.trials[0].value:.4f}")
    print(f"Best settings:     {study.best_value:.4f} (trial {study.best_trial.number})")
    BEST_PATH.write_text(json.dumps(study.best_params, indent=2) + "\n")
    print(json.dumps(study.best_params, indent=2))


if __name__ == "__main__":
    main()
