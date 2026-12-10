# Medical Insurance Cost Prediction

An educational machine-learning project that estimates **observed medical charges** from demographic and health-related features. The repository contains a reproducible modelling pipeline, a Gamma Generalized Linear Model (GLM) benchmark, an XGBoost challenger, evaluation diagnostics, and a Streamlit demonstration interface.

> **Important scope statement:** this project predicts historical medical charges in a small public-style demonstration dataset. It does **not** calculate insurance premiums, produce an actuarially approved tariff, make underwriting decisions, or provide medical advice. A predicted charge must not be interpreted as a quote or a recommended insurance rate.

---

## Contents

- [Project overview](#project-overview)
- [What the project does](#what-the-project-does)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Reproduced results](#reproduced-results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Run the modelling pipeline](#run-the-modelling-pipeline)
- [Run the Streamlit application](#run-the-streamlit-application)
- [Generated outputs](#generated-outputs)
- [Original project reproduction](#original-project-reproduction)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future improvements](#future-improvements)

## Project overview

Medical expenditure varies across individuals and populations. Predictive models can help explore relationships between observed characteristics and historical healthcare charges. This project uses a compact tabular dataset to demonstrate a basic end-to-end workflow:

1. Validate the input data and remove exact duplicate records.
2. Split the data into training and holdout sets.
3. Fit preprocessing transformations using the training data.
4. Train a Gamma GLM benchmark and an XGBoost regression challenger.
5. Evaluate predictions on the holdout set.
6. Export evaluation summaries, predictions, diagnostic tables, and fitted model artifacts.
7. Load a fitted model in a simple Streamlit interface for an interactive estimate.

The repository also documents issues found while reproducing the original notebook-based project. The rebuilt pipeline is kept separate from the original notebooks so that reproduction findings are not confused with changes made during redevelopment.

## What the project does

| Component | Purpose |
|---|---|
| Data validation | Checks required columns and positive, non-missing target values |
| Duplicate handling | Removes exact duplicate rows |
| Preprocessing | Median imputation and standardization for numeric variables; most-frequent imputation and one-hot encoding for categorical variables |
| Gamma GLM | Interpretable statistical benchmark for positive continuous charges |
| XGBoost | Non-linear tree-based regression challenger |
| Evaluation | MAE, RMSE, R², mean prediction, mean actual, and aggregate predicted-to-actual ratio |
| Diagnostics | Holdout calibration by predicted-value band and descriptive smoker-group error summaries |
| Streamlit app | Interactive demonstration using a saved model |

## Dataset

The expected input file is named `insurance.csv` and should be placed at `data/insurance.csv`.

The pipeline expects these seven columns:

| Column | Description |
|---|---|
| `age` | Age |
| `sex` | Sex category as represented in the source data |
| `bmi` | Body mass index |
| `children` | Number of children/dependants recorded |
| `smoker` | Smoking-status category |
| `region` | Geographic region category |
| `charges` | Observed medical charges; modelling target |

The supplied dataset used for the recorded run contained **1,338 rows and 7 columns**. It had one exact duplicate, leaving **1,337 rows** after deduplication. The fixed 80/20 split produced **1,069 training records and 268 holdout records**.

The CSV is not stored in this repository. Before obtaining or redistributing a dataset, verify its source, licence, and permitted use. See [data/README.md](data/README.md) for the expected file location and schema.

## Methodology

### Target and predictors

The target is `charges`. The predictors used by the current pipeline are:

- Numeric: `age`, `bmi`, `children`
- Categorical: `sex`, `smoker`, `region`

### Data preparation

- Exact duplicate rows are removed.
- The target must be non-missing and strictly positive.
- Numeric predictors are median-imputed and standardized.
- Categorical predictors are imputed using the most frequent category and one-hot encoded.
- Preprocessing is fitted inside each model pipeline, using training data only, to avoid fitting transformations on the holdout set.

### Train/holdout design

The current implementation uses a random 80/20 train/holdout split with `random_state=42`. This supports repeatable demonstration results, but it is not a substitute for temporal, external, or prospective validation.

### Models

**Gamma GLM benchmark**

A scikit-learn `GammaRegressor` with `alpha=1.0` and a log link is used as a statistical benchmark. It is a deliberately simple baseline, not a complete actuarial pricing model or a fully specified tariff.

**XGBoost challenger**

The optional XGBoost challenger uses the following current settings:

- 500 estimators
- Maximum tree depth: 3
- Learning rate: 0.03
- Row subsampling: 0.85
- Column subsampling: 0.85
- L2 regularization: 5.0
- Squared-error regression objective
- Random state: 42

XGBoost is loaded as an optional dependency at training time. If it is unavailable, the Gamma GLM benchmark can still run.

### Evaluation measures

- **MAE:** average absolute prediction error, in the target's units.
- **RMSE:** square root of mean squared error; larger errors receive more weight.
- **R²:** proportion of holdout target variation explained by the model relative to a mean-only baseline.
- **Aggregate predicted-to-actual ratio:** sum of predicted values divided by sum of actual values on the holdout set. A value near 1 indicates aggregate alignment on this holdout, but does not establish adequate pricing or calibration across risk groups.

The pipeline also produces calibration summaries across quantile bands of XGBoost predictions and descriptive error summaries by smoker status. These are exploratory diagnostics, not a formal fairness assessment.

## Reproduced results

The following results were recorded for the supplied dataset using the current rebuild, after exact duplicate removal and the fixed 80/20 split:

| Model | MAE | RMSE | R² | Aggregate predicted / actual |
|---|---:|---:|---:|---:|
| Gamma GLM benchmark | 7,612.14 | 11,237.41 | 0.3128 | 0.8408 |
| XGBoost challenger | 2,524.70 | 4,292.06 | 0.8997 | 1.0128 |

These are **single random-holdout results** from this dataset and implementation. They are included for reproducibility and comparison within this demonstration. They should not be treated as evidence of performance on another population, future experience, or a real insurance portfolio. The aggregate ratio is a portfolio-level diagnostic only; it is not proof of rate adequacy.

## Repository structure

```text
.
├── app.py                         # Streamlit demonstration interface
├── data/
│   └── README.md                  # Dataset placement and expected schema
├── docs/
│   └── original-reproduction.md   # Findings from the original notebooks
├── src/
│   └── train.py                   # Data validation, training and evaluation
├── tests/
│   └── test_train.py              # Input validation tests
├── .github/
│   └── workflows/
│       └── tests.yml              # GitHub Actions test workflow
├── .gitignore
└── requirements.txt
```

Generated model files and evaluation outputs are written to `artifacts/`, which is excluded from version control. The input CSV is also intentionally excluded.

## Installation

Python 3.10 or newer is recommended.

Clone the repository:

```bash
git clone https://github.com/abhhimanyu29/insurance-pricing-risk-prediction.git
cd insurance-pricing-risk-prediction
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the permitted `insurance.csv` dataset at:

```text
data/insurance.csv
```

## Run the modelling pipeline

From the repository root:

```bash
python src/train.py --data data/insurance.csv --output artifacts
```

The script prints a JSON evaluation summary to the terminal and writes the generated files to `artifacts/`.

To run the input validation tests:

```bash
python -m pytest -q
```

A GitHub Actions workflow is configured to run the tests on pushes and pull requests. Check the repository's **Actions** tab for the current workflow result.

## Run the Streamlit application

First train the models using the command above. Then launch the app:

```bash
streamlit run app.py
```

The application loads the saved XGBoost model when available; otherwise, it falls back to the saved Gamma GLM model. Enter the input features in the interface to view an estimated medical-charge value.

The app is a local demonstration. A hosted public deployment is not currently claimed by this repository.

## Generated outputs

The training script writes the following files to `artifacts/`:

| File | Contents |
|---|---|
| `evaluation.json` | Dataset split details and evaluation metrics |
| `holdout_predictions.csv` | Actual holdout charges and model predictions |
| `calibration_by_predicted_band.csv` | Mean actual and predicted charges by XGBoost prediction band |
| `smoker_subgroup_diagnostics.csv` | Holdout record counts, mean actual/predicted charges, and MAE by smoker category |
| `gamma_glm.joblib` | Fitted Gamma GLM pipeline |
| `xgboost_challenger.joblib` | Fitted XGBoost pipeline, when XGBoost training succeeds |

These files are generated locally and are not committed by default.

## Original project reproduction

The project began with a notebook-based implementation containing four notebooks:

- `1DataProcessing.ipynb`
- `2EDA.ipynb`
- `3FeatureEngineering.ipynb`
- `4MLModels.ipynb`

The first three notebooks were executed successfully in sequence on working copies. The fourth notebook's modelling/tuning cells ran, but downstream diagnostic cells failed because of notebook-state and variable-definition issues. The detailed observations are recorded in [docs/original-reproduction.md](docs/original-reproduction.md).

The current `src/train.py` implementation is a separate rebuild. Its results must not be described as a successful reproduction of the original notebook model.

## Limitations and responsible use

This project is a learning and demonstration exercise. Important limitations include:

1. **Small dataset:** 1,337 unique records are not sufficient to establish robust performance across healthcare systems, insurers, regions, or populations.
2. **No temporal or external validation:** a random holdout does not show how the model performs on future data or a different population.
3. **Charges are not premiums:** observed medical charges are not the same as insurance claim costs, pure premiums, or commercial premiums.
4. **No frequency/severity decomposition:** the dataset provides an aggregate charge target and does not support separate modelling of claim frequency and claim severity.
5. **No full pricing build-up:** expenses, commissions, reinsurance, taxes, capital costs, risk margins, profit provisions, credibility adjustments, and regulatory requirements are not modelled.
6. **No causal interpretation:** predictive associations do not establish that a feature causes a change in medical expenditure.
7. **No formal fairness or compliance review:** subgroup summaries are descriptive only and do not demonstrate fairness, legality, or regulatory suitability.
8. **No production controls:** the project does not include production monitoring, model governance approval, security controls, or operational underwriting safeguards.

Do not use this model to set real premiums, make coverage decisions, determine eligibility, or make individual healthcare decisions.

## Future improvements

Potential next steps for a more rigorous actuarial and machine-learning study include:

- Add repeated cross-validation and bootstrap uncertainty intervals.
- Evaluate calibration and error stability across meaningful subpopulations.
- Compare alternative GLM specifications and distributional assumptions.
- Investigate feature transformations, interactions, and residual diagnostics.
- Add a temporal or genuinely external validation dataset.
- Separate claim frequency and severity if suitable exposure and claim-level data become available.
- Develop a documented pricing framework that distinguishes expected claims cost from expenses, risk margin, capital, and commercial loadings.
- Add model versioning, reproducible environment locking, and deployment monitoring.
- Complete a formal fairness, privacy, and regulatory assessment before any real-world use.

---

## Acknowledgements

This repository documents a rebuild of a recovered notebook-based medical insurance cost prediction project. The original notebooks and the rebuilt implementation are treated as separate artifacts, with reproduction findings documented rather than silently rewriting the original workflow.
