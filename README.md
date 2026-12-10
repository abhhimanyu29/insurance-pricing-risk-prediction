# Medical Insurance Cost Modelling — Actuarial-Oriented Rebuild

A separate, reproducible implementation built after reviewing the recovered notebook project. The original notebooks are retained under `original/` and are not silently repaired.

## Scope

This project predicts observed medical charges using a Gamma GLM benchmark and an XGBoost challenger. It adds holdout calibration diagnostics, descriptive smoker subgroup diagnostics, and a marginal empirical residual interval.

**Important:** predicted charges are not insurance premiums or a filed rate. This dataset has aggregate charges only, so claim frequency and severity cannot be modelled separately. No expense provision, commission, reinsurance, capital cost, risk margin, tax, regulatory constraint, or credibility adjustment is included.

## Run

```bash
python -m pip install -r requirements.txt
python src/train.py --data data/insurance.csv --output artifacts
```

Outputs include `evaluation.json`, `calibration_by_predicted_band.csv`, `smoker_subgroup_diagnostics.csv`, `holdout_predictions.csv`, and serialized models.

## Method

- Remove exact duplicate records; retain non-positive-target validation.
- Fixed 80/20 holdout (`random_state=42`).
- Fit preprocessing on training data only, with median numeric imputation, standardization, and one-hot categorical encoding.
- Benchmark: Gamma GLM with log link.
- Challenger: regularized XGBoost regressor.
- Report MAE, RMSE, R², mean prediction/actual and aggregate prediction-to-actual ratio.
- Calibration and subgroup diagnostics are descriptive; small subgroup counts are flagged.

## Rebuild execution (local run)

On the supplied CSV, the rebuilt workflow completed successfully (fixed 80/20 split, 1,069 train / 268 test rows after duplicate removal):

| Model | MAE | RMSE | R² | Aggregate predicted / actual |
|---|---:|---:|---:|---:|
| Gamma GLM benchmark | 4,461.09 | 6,852.17 | 0.7445 | 0.9123 |
| XGBoost challenger | 2,489.44 | 4,260.04 | 0.9012 | 1.0103 |

These are results on this one random holdout only. They should not be compared directly with the original notebook unless the exact feature matrix and split are identical. The aggregate ratio is a portfolio-level diagnostic, not proof of rate adequacy.

## Validation and limitations

This is a small, single-dataset demonstration, not production underwriting. There is no temporal/external validation, no causal inference, no actuarial credibility analysis, and no formal fairness or regulatory review. The empirical residual interval is marginal and must not be represented as a conditional guarantee.

## Original project

The `original/` folder contains the source ZIP's notebooks, README and LICENSE. The reproduction log is in `docs/original-reproduction.md`. The original notebooks are preserved as recovered; the rebuilt code is separate.
