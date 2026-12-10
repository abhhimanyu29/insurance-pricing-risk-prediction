# Original project reproduction record

## Inputs and preservation
- Original archive: `Insurance-Pricing-Risk-Prediction-System-main`
- Dataset: 1,338 rows and 7 columns; one exact duplicate; no missing values in the inspected CSV.
- Original notebooks were not modified. Execution compatibility substitutions, where needed, were made only in working copies.

## Sequential workflow
- `1DataProcessing.ipynb`: executed; duplicate removal yielded 1,337 rows.
- `2EDA.ipynb`: executed.
- `3FeatureEngineering.ipynb`: executed; model-ready output had 1,337 rows and 21 columns.
- `4MLModels.ipynb`: model fitting and tuning cells executed in sequence. Reported holdout metrics in the notebook were reproduced in the prior run: Linear Regression R² 0.8861; XGBoost R² 0.8982; tuned XGBoost R² 0.9000. The tuned model's reported 5-fold CV R² was 0.8457.

## Recorded notebook defects
- Feature-importance cell references `xgb.feature_importances_` after `xgb` has been reassigned to the unfitted base estimator used by `GridSearchCV`; the fitted estimator is `best_xgb`.
- A later cell references `importance` after the earlier feature-importance cell fails.
- Correlation heatmap references `numeric_df`, which is not defined in the modelling notebook's own execution path and depends on prior notebook state.
- A Matplotlib style compatibility substitution was used in the execution copy only.

## Interpretation
The notebook metrics are a reproduction record for this dataset/split, not independent external validation. They do not establish premium adequacy, fairness, causal effects, or production readiness.
