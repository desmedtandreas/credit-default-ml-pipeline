# Credit Default Prediction — End-to-End ML Pipeline

[![CI](https://github.com/desmedtandreas/credit-default-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/desmedtandreas/credit-default-ml-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A reproducible machine learning pipeline that predicts the probability that a loan will default, based on loan characteristics, applicant information, company financials and account behaviour. The model is a **stacked ensemble of XGBoost, LightGBM and CatBoost** with a logistic regression on top, optimised and evaluated on **ROC AUC**.

The project started as a set of notebooks for a team machine learning challenge on real bank data, where it finished **2nd**. This repository rebuilds that work as a structured Python package: configurable, tested, leakage-free and runnable end to end with one command.

## Data and confidentiality

The original dataset is confidential and is **not** part of this repository. To be able to publish the pipeline:

- **No data** of any kind is included: no rows, no aggregated statistics, no exploratory analysis, findings or plots of the original data.
- **The schema is abstracted.** All column names are replaced by generic, descriptive names (e.g. `behaviour_score_avg`, `overdrawn_days_private_12m`), and the original set of around 200 columns is reduced to a representative subset of 52 that keeps the same *kinds* of features: loan terms, dates, applicant codes, company financials and account behaviour over several time windows.
- **No names.** The data provider and the team members are not mentioned.
- **Synthetic data.** [`synthetic.py`](src/credit_default/synthetic.py) generates an artificial dataset with this schema, including the messiness of real data: missing values, combined codes, constant and duplicated columns, and an imbalanced target (~5% defaults). The relation between features and target is invented, so **results on synthetic data say nothing about the original data or the original results**.

## Scope

The only goal of this project is to **maximise predictive performance, measured as ROC AUC** on unseen loans. The following were deliberately **not** considered:

- **Fairness and bias.** The schema contains demographic attributes (gender, nationality) that are used as ordinary features. No fairness metrics, bias mitigation or protected-attribute analysis were done.
- **Explainability.** No SHAP values, reason codes or interpretable scorecards.
- **Calibration and decisions.** The output is a ranking score; probabilities are not calibrated and no cut-off or cost-based decision rule is chosen.
- **Production concerns.** No monitoring, drift detection, model governance or regulatory validation.

The pipeline is therefore a showcase of ML engineering, **not** a credit scoring model fit for real lending decisions.

## Pipeline

```mermaid
flowchart LR
    A[CSV] --> B[FeatureEngineer]
    B --> C[ColumnPruner]
    C --> D[OrdinalCategoryEncoder]
    D --> E1[XGBoost]
    D --> E2[LightGBM]
    D --> E3[CatBoost]
    E1 & E2 & E3 -->|out-of-fold probabilities| F[Logistic regression]
    F --> G[default probability]
```

All steps are scikit-learn transformers inside **one `Pipeline` object**. It is fitted on training data only and saved as a whole, so cross-validation folds, the test set and new data to score always go through exactly the same transformations.

| Step | What it does |
|---|---|
| `FeatureEngineer` | Splits combined applicant codes (`"A-B"` → applicant 1 / applicant 2); turns application and maturity dates into years, loan duration and amount per day; buckets account-activity months into a relationship tier; combines profit and loss into net profit. Purely row-wise: every feature comes from the row itself. |
| `ColumnPruner` | Learns on the training data which columns to drop: constant columns, columns with more than 80% missing values, and exact duplicates (also when relabelled, e.g. a code and its description). |
| `OrdinalCategoryEncoder` | Maps categories to integer codes learned on the training data. Unseen categories and missing values get fixed codes, so the same category always gets the same code. |
| `StackingClassifier` | XGBoost, LightGBM and CatBoost, combined by a logistic regression trained on their out-of-fold predictions (5-fold, stratified). Missing values are handled natively by the boosting models. |

## Evaluation

- **Stratified 80/20 split**: the test set keeps the ~5% default rate and is only used once, for the final score.
- **5-fold stratified cross-validation** of the *complete* pipeline on the training part: preprocessing is refitted inside every fold, so nothing leaks from validation data.
- **Hyperparameter tuning** (`--tune`): randomized search with stratified CV per base model, on the training set only. The best parameters are written to `tuned_params.yaml` and used for the stacked model.
- Reported: train, CV (mean ± std) and test ROC AUC, plus the test AUC of every base model.

### Results on the synthetic data

Default configuration, `make data && make train`:

| | ROC AUC |
|---|---|
| Train | 0.998 |
| 5-fold CV (train part) | 0.881 ± 0.022 |
| Test | 0.896 |
| — XGBoost alone | 0.896 |
| — LightGBM alone | 0.891 |
| — CatBoost alone | 0.892 |

<img src="docs/roc_curve_synthetic.png" alt="ROC curve on synthetic data" width="420">

The gap between train and test AUC is typical for boosted trees, which can almost memorise the training set; the CV and test scores are the numbers that matter. Again: these numbers only reflect how the synthetic data was generated.

## Quickstart

```bash
git clone https://github.com/desmedtandreas/credit-default-ml-pipeline.git
cd credit-default-ml-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make data      # synthetic training set (8,000 loans) and scoring set (2,000 loans)
make train     # cross-validate, train and evaluate the stacked model (~4 min)
make predict   # score data/scoring.csv
make test      # unit tests
```

Training writes to `artifacts/`:

| File | Content |
|---|---|
| `model.joblib` | the fitted pipeline (preprocessing + stacked model) |
| `metrics.json` | AUC scores, CV folds, dropped columns, parameters used |
| `roc_curve.png` | ROC curves on train and test |
| `tuned_params.yaml` | best hyperparameters (only with `--tune`) |
| `predictions.csv` | `loan_id`, `default_probability` (after `make predict`) |

Other options:

```bash
python -m credit_default.train --tune                # tune the base models first
python -m credit_default.train --skip-cv             # faster, without cross-validation
python -m credit_default.train --data path/to/train.csv --output-dir runs/exp1
python -m credit_default.predict --model runs/exp1/model.joblib --input new_loans.csv --output scores.csv
```

### Using your own data

Provide a CSV with an identifier column and a 0/1 target column, and adjust [`configs/config.yaml`](configs/config.yaml): the column names under `data` and `features`, the pruning thresholds, model hyperparameters and search spaces. Feature engineering steps whose columns are not configured are simply skipped.

## Project structure

```
credit-default-ml-pipeline/
├── configs/
│   └── config.yaml          # data paths, feature columns, model parameters, search spaces
├── src/credit_default/
│   ├── synthetic.py         # synthetic dataset generator
│   ├── data.py              # loading and splitting into X, y, ids
│   ├── features.py          # FeatureEngineer, ColumnPruner, OrdinalCategoryEncoder
│   ├── models.py            # base models, stacking, full pipeline
│   ├── tuning.py            # randomized search per base model
│   ├── evaluate.py          # AUC, cross-validation, ROC plot
│   ├── train.py             # CLI: tune / cross-validate / train / save
│   └── predict.py           # CLI: score new data
├── tests/                   # unit tests for features, pipeline and data generator
├── docs/                    # figures for this README
├── .github/workflows/ci.yml # lint, tests and an end-to-end run on every push
├── Makefile
└── pyproject.toml
```

## Design choices

- **From notebooks to a package.** Exploration and experiments stayed in notebooks; everything needed to reproduce the model lives in importable, tested modules with a command-line interface.
- **One fitted object for preprocessing and model.** Feature engineering, column selection and encoding are learned on training data and stored with the model, so scoring new data cannot use different category codes or depend on other datasets.
- **Data-driven column pruning instead of a hand-written drop list.** Constant, mostly-missing and duplicated columns are detected automatically and inside every CV fold, which keeps the pipeline reusable on a different schema.
- **Regularised boosting defaults.** Shallow trees, row and column subsampling (with the settings LightGBM and CatBoost need for subsampling to actually take effect) and L2 regularisation, because the train/validation gap was the main problem in the first notebook version.
- **AUC-oriented and imbalance-aware.** No resampling or class weights: ROC AUC only depends on the ranking, so stratified splitting is enough.
- **Reproducibility.** Fixed seeds, configuration in YAML, pinned minimum versions, and CI that runs the whole pipeline on synthetic data.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · SciPy · Matplotlib · pytest · Ruff · GitHub Actions

## License

[MIT](LICENSE)
