# Credit Risk Prediction

An end-to-end demonstration that estimates loan-default probabilities from
applicant and loan information. It includes a reproducible training pipeline,
saved model and evaluation artifacts, a Streamlit dashboard, individual SHAP
explanations, and CSV batch scoring.

> **Responsible use:** This is a portfolio demonstration, not a lending or
> underwriting tool. It has not been validated for production lending,
> fairness, or regulatory requirements. Do not use it as the sole basis for a
> credit decision.

## Architecture

```text
data/raw/dataset.csv
        |
        v
src/preprocessing.py  ->  src/train.py  ->  models/credit_risk_model.joblib
                               |                         |
                               v                         v
                     training_metrics.json        app/app.py
                                                        |
                              +-------------------------+------------------+
                              |                         |                  |
                       Performance dashboard     Single scoring      Batch CSV
                                                   + TreeSHAP
```

- `src/preprocessing.py` validates, deduplicates, splits, cleans, imputes,
  encodes, and scales data.
- `src/train.py` selects and tunes a classifier, compares calibration, selects
  the operating threshold, and stores the trained artifact and validation
  results.
- `src/evaluate.py` evaluates the saved model on the deterministic test split
  and saves the final test metrics and confusion matrix.
- `src/predict.py` applies the stored model, calibrator, threshold, and risk
  categories. `src/explain.py` creates individual TreeSHAP explanations.
- `app/app.py` presents the performance dashboard, individual predictions,
  explanations, and batch CSV scoring.

## Dataset and preprocessing

The local input is `data/raw/dataset.csv`, with 32,581 rows and 12 columns,
including the binary `loan_status` target. Its source and redistribution
license are not documented in this project, so the raw CSV is excluded from
the deployment repository. Supply a properly licensed copy at that path to
re-run training.

The model uses these eight features:

`person_income`, `person_home_ownership`, `person_emp_length`, `loan_intent`,
`loan_amnt`, `loan_percent_income`, `cb_person_default_on_file`, and
`cb_person_cred_hist_length`.

`person_age` is excluded as a protected characteristic/proxy. `loan_grade` and
`loan_int_rate` are excluded because they encode prior underwriting and
pricing decisions. Exact duplicate rows are removed before a stratified
60/20/20 train/validation/test split. Invalid values are marked missing, then
numeric values are median-imputed and scaled; categorical values are
most-frequent-imputed and one-hot encoded. Preprocessing is fitted on training
data only. Unseen categories at prediction time are ignored by the encoder.

The saved split contains 19,376 training rows, 6,459 validation rows, and
6,459 test rows.

## Model development and threshold selection

Logistic Regression is the baseline. The saved model uses XGBoost, selected
with `RandomizedSearchCV` on the training partition (three-fold
cross-validation, 12 parameter samples), scored by average precision (PR-AUC).
Its best training-CV average precision was 0.7998.

Calibration methods were compared using five-fold out-of-fold predictions on
the validation partition:

| Calibration | Validation Brier score |
| --- | ---: |
| Raw probabilities | 0.084154 |
| Platt / sigmoid | **0.083545** |
| Isotonic | 0.083743 |

Platt calibration was retained because it had the lowest validation Brier
score. The operating threshold is **0.35618**: it maximizes F1 on
cross-validated validation probabilities. The calibrator and threshold are
fit/selected without using test results. The test partition is reserved for
final evaluation.

## Evaluation results

The following are the saved results. Validation scores use out-of-fold
validation probabilities; test scores use the single saved final test
evaluation.

| Metric | Validation (OOF) | Test |
| --- | ---: | ---: |
| Accuracy | 0.8820 | 0.8830 |
| Precision | 0.7571 | 0.7584 |
| Recall | 0.6801 | 0.6834 |
| F1 | 0.7165 | 0.7190 |
| ROC-AUC | 0.9048 | 0.9043 |
| Average Precision (PR-AUC) | 0.8165 | 0.8211 |
| Brier score | 0.0835 | 0.0815 |

The test confusion matrix at the selected threshold is:

| Actual \ Predicted | Non-default | Default |
| --- | ---: | ---: |
| Non-default | 4,736 | 308 |
| Default | 448 | 967 |

The dashboard shows the saved test metrics and confusion matrix. Its ROC and
precision-recall curves are based on out-of-fold validation predictions, not
on further test-set selection.

## Application screenshots

![Performance dashboard showing saved test and validation metrics](docs/screenshots/performance-dashboard.png)

![Test confusion matrix and validation ROC curve](docs/screenshots/validation-curves.png)

![Validation precision-recall curve](docs/screenshots/validation-pr-curve.png)

![Single-customer calibrated probability and risk category](docs/screenshots/single-prediction.png)

![Individual TreeSHAP waterfall explanation](docs/screenshots/single-prediction-shap.png)

## Installation and use

Use Python 3.13 and install the pinned runtime dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the saved application from the project root:

```powershell
python -m streamlit run app/app.py
```

For training, put the licensed dataset at `data/raw/dataset.csv`, then run:

```powershell
python -m src.train --algorithm xgboost
python -m src.evaluate
```

`src.train` also supports `--algorithm logistic_regression` for the baseline.
`src.evaluate` is intended to run once after training to save the final test
results. The optional `python -m src.prepare_data` command creates processed
split files for the preprocessing workflow.

The batch CSV must contain all eight model input columns. Additional columns,
including an optional `loan_status`, are not used for scoring and are retained
in the downloaded results.

## Streamlit Community Cloud deployment

The app loads its model relative to the project root from
`models/credit_risk_model.joblib`; the saved artifact and metrics are
approximately 0.94 MB and 0.44 MB. They are explicitly included by
`.gitignore` exceptions. The app does not need the raw training dataset at
runtime.

To deploy after creating and authorizing a GitHub repository:

1. Push the project files, including `models/credit_risk_model.joblib`,
   `models/training_metrics.json`, and `docs/screenshots/`.
2. In Streamlit Community Cloud, choose **Create app**, select that repository
   and branch, set the main file to `app/app.py`, and choose Python 3.13 in the
   advanced settings.
3. Deploy, then verify the dashboard, single-application form, batch CSV
   scoring, and SHAP explanation at the generated public URL.

This workspace has no Git repository or GitHub remote, so it has not been
pushed or deployed. No public URL exists yet; publishing requires the owner's
GitHub authorization and deployment action.

## Explainability and limitations

The individual TreeSHAP waterfall explains the underlying XGBoost model's raw
output (log-odds), before Platt calibration. It is not a causal explanation
and does not explain the calibrator's probability adjustment. The app labels
the model's calibrated probability and applies the saved threshold to produce
binary predictions; Low/Medium/High categories are illustrative, not lending
policy.

Calibration and performance can change across populations and over time.
Fairness, privacy, regulatory, data-drift, and production monitoring
requirements are outside this project's validation.

## Tests

Run the complete test suite:

```powershell
python -m unittest discover -s tests -v
```
