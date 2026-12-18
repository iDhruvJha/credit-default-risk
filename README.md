# Credit Default Risk Predictor

Predicts how likely a loan applicant is to have repayment difficulties, and
explains why, using the Home Credit Default Risk dataset.

**[Try the live app](https://credit-default-risk-bcretixdp56dmryedgskrj.streamlit.app/)**. It is on a free host, so
if nobody has visited for a while it may need a minute to wake up.

![The app: an applicant's details on the left; on the right, the predicted risk, the decision against the approval cutoff, and a chart of the features that raised and lowered the risk](docs/app.png)

**Status:** complete: tuned model scored once on the held-out test set, with an
approval cutoff, explanations, a fairness check and an app.

## Final result

On the held-out test set (61,503 applications, scored once):


| Model                       | ROC-AUC   | PR-AUC    | Brier      |
| ----------------------------- | ----------- | ----------- | ------------ |
| Logistic regression, no age | 0.749     | 0.235     | 0.0683     |
| **LightGBM, tuned**         | **0.790** | **0.293** | **0.0654** |

95% bootstrap intervals: ROC-AUC 0.784 to 0.796; lead over the logistic
regression 0.037 to 0.045. The test score matches cross-validation (0.787), so
the model was not overfitted to the training split.

**Approval cutoff.** Assuming a default costs 10 times as much as turning away
a customer who would have repaid (the data has no profit figures), rejecting is
cheaper above a predicted risk of 1/11 = 9.1%. On the test set that cutoff:


|                                   |                                     |
| ----------------------------------- | ------------------------------------- |
| Approves                          | 72.5% of applicants                 |
| Default rate among approved       | 3.6% (8.1% if everyone is approved) |
| Defaulters rejected               | 67.6%                               |
| Good customers rejected           | 24.0%                               |
| Cost saving vs approving everyone | 40.3%                               |

The cutoff relies on calibrated probabilities. They are: in every tenth of
applicants the predicted and actual default rates differ by under 0.7 points.
`reports/selected_model.json` also has cutoffs for 5:1 and 20:1.

**What drives the score** (mean absolute SHAP value, `reports/figures/shap_importance.png`):
the external credit scores dominate, then loan size and term, employment length,
employer type and late payments on earlier Home Credit loans.

**Fairness.** Gender and age are not model inputs. On the test set:

- *Gender:* equally accurate for women and men (ROC-AUC 0.787 each) and
  calibrated within each (error under 0.01). Men are approved less often (66% vs
  76%), in line with their higher actual default rate (10.2% vs 7.0%). Among
  people who repaid, 29% of men and 21% of women would be rejected.
- *Age:* the largest gap. Approval rises from 54% for under-30s to 87% for 60
  and over, a ratio of 0.62, below the common four-fifths (0.8) rule of thumb.
  Scores are calibrated within every age band, so this follows real differences
  in default rates (11.3% vs 5.0%), carried by inputs such as employment length
  and loan history. But 42% of under-30s who repaid would be rejected, against
  11% of over-60s. Whether that is acceptable is a policy decision, not a
  modelling one; options include a separate review of rejected young
  applicants, or a cutoff per group where the law permits it.

Full tables: `reports/fairness.json`.

## Development results

Mean of 5-fold cross-validation on the training split (246,008 applications):


| Model                        | ROC-AUC   | PR-AUC    |
| ------------------------------ | ----------- | ----------- |
| No-skill reference           | 0.500     | 0.081     |
| Logistic regression          | 0.747     | 0.226     |
| Logistic regression, no age  | 0.747     | 0.226     |
| LightGBM, application table  | 0.755     | 0.237     |
| + ratios                     | 0.763     | 0.246     |
| + credits from other lenders | 0.771     | 0.258     |
| **+ Home Credit history**    | **0.787** | **0.279** |
| Check: all features plus age | 0.788     | 0.280     |

The logistic regressions use the application table only. The LightGBM models
leave out age, except in the last row. Gender is not a model input.

Tuning (29 Optuna trials on separate 3-fold splits) chose smaller, more
regularised trees. Re-checked on the 5 folds above, it scored 0.7873 against
0.7868 for the starting settings, ahead in 4 of 5 folds: a small gain, within
fold-to-fold noise.

## Setup (Windows PowerShell)

With Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

`requirements.txt` holds only what the app needs, for deployment;
`requirements-dev.txt` adds the tools for training, notebooks and tests.

## Get the data

1. Sign in to Kaggle and accept the rules of the
   [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
   competition.
2. Choose **Download All** and unzip the CSV files directly into `data/raw/`.

The data is not included in this repository.

## Load the data

```powershell
.\.venv\Scripts\python.exe -m src.load_data
```

This builds `data/processed/home_credit.duckdb`, with one table per CSV, and
checks row counts, applicant IDs and the target column.

## Explore and train the baseline

Open `notebooks/01_exploration.ipynb`, or train the baseline (takes a few
minutes):

```powershell
.\.venv\Scripts\python.exe -m src.train_baseline
```

Train LightGBM with each feature group (about 15 minutes):

```powershell
.\.venv\Scripts\python.exe -m src.train_lightgbm
```

## Tune, select and test

Each step reads the previous step's output. The test set is scored once only:
`src.score_test` refuses to run again once `reports/test_metrics.json` exists.

```powershell
.\.venv\Scripts\python.exe -m src.tune           # about 30 minutes, resumable
.\.venv\Scripts\python.exe -m src.select_model   # about 20 minutes
.\.venv\Scripts\python.exe -m src.score_test     # final model and test score
.\.venv\Scripts\python.exe -m src.explain        # SHAP importance and chart
.\.venv\Scripts\python.exe -m src.fairness       # gaps by gender and age
```

## Run the apps

**`app.py`, the deployable app.** Enter an applicant in a form and see the
predicted risk, the decision and the reasons. Needs only `models/lightgbm.txt`
and `models/app_defaults.json`, not the Kaggle data. Fields not on the form take
a typical applicant's value (training medians and most common categories), so
the score reflects what was entered.

Policy checks run before the model. The data holds only loans Home Credit had
approved, so the model has never seen, say, an applicant with no income or a
loan larger than any in the data, and scores them as if they were ordinary.
Amounts outside the training range, or a loan or repayment larger relative to
income than for 99% of real applicants, are referred for manual review with the
reason shown.

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

**`explore.py`, local only.** Browse Kaggle's 48,744 unlabelled applicants,
scored and explained. Needs the local database, so it cannot be deployed.

```powershell
.\.venv\Scripts\streamlit.exe run explore.py
```

After retraining, refresh the app's summary figures:

```powershell
.\.venv\Scripts\python.exe -m src.export_app
```

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository. `.gitignore` keeps the Kaggle data
   and database out, and keeps the two files the app needs in `models/`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and
   choose **Create app** > **Deploy a public app from GitHub**.
3. Pick the repository and branch, set the main file to `app.py`, and under
   **Advanced settings** choose Python 3.12.
4. Choose **Deploy**. The first build installs `requirements.txt` and takes a
   few minutes.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Structure

```
data/raw/         Kaggle CSVs (not in git)
data/processed/   DuckDB database (not in git)
notebooks/        exploration
src/config.py     paths and expected tables
src/load_data.py  CSVs -> DuckDB, with checks
src/prepare.py    cleaning and the train/test split
src/train_baseline.py  logistic regression baseline
src/features.py   ratios and credit history features
src/train_lightgbm.py  LightGBM, one feature group at a time
src/tune.py       Optuna search for LightGBM settings
src/cutoff.py     cost-based approval cutoff and calibration
src/select_model.py    final settings and cutoff, by cross-validation
src/score_test.py one-time test score; saves models/lightgbm.txt
src/predict.py    scoring and per-applicant SHAP reasons
src/explain.py    overall SHAP importance
src/fairness.py   decision and accuracy gaps by gender and age
src/export_app.py summary figures for the deployed app
src/applicant.py  turns the app's form into model inputs
src/charts.py     reasons chart shared by both apps
app.py            deployable Streamlit app (form)
explore.py        local Streamlit app (browses the Kaggle applicants)
models/           final model and app figures (in git); anything else ignored
reports/          saved metrics and figures
tests/            tests on small made-up data
```
