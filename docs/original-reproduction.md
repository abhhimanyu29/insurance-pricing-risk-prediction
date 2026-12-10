# Original project reproduction record

## Inputs and scope
- Recovered source archive: four notebooks (`1DataProcessing.ipynb` through `4MLModels.ipynb`), README and LICENSE.
- Supplied dataset: `insurance.csv`, 1,338 rows and 7 columns.
- Exact duplicate rows in raw data: 1. After deduplication: 1,337 rows.
- Fields: age, sex, BMI, children, smoker, region and charges.

## Reproduction
- Notebook 1: executed using a working copy. A deprecated Matplotlib style identifier was substituted in the execution copy only; the source notebook was not altered.
- Notebook 2: executed successfully.
- Notebook 3: executed successfully; model-ready output contained 1,337 rows and 21 columns.
- Notebook 4: model fitting/tuning cells ran, but downstream diagnostics failed.

## Observed notebook-state failures
- Feature-importance cell: `NotFittedError` because `xgb` referred to an unfitted estimator at the point `feature_importances_` was accessed.
- Later importance cell: `NameError` because `importance` was never created after the prior cell failed.
- Numeric diagnostics cell: `NameError` because `numeric_df` was not defined in the modelling notebook's own execution state.

## Reproducibility caution
Notebook execution depends on sequential kernel state and package versions. The original notebook files are preserved as recovered; no silent edits are made to them. The separate rebuild in `src/train.py` is not a reproduction of the original notebook model.
