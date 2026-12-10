# Medical Insurance Cost Modelling — Actuarial-Oriented Rebuild

A separate, reproducible implementation built after reviewing the recovered notebook project. The original source archive was inspected and its reproduction issues are documented separately; original notebooks are not silently repaired.

## Scope

This project predicts observed medical charges using a Gamma GLM benchmark and an XGBoost challenger. It generates holdout calibration-by-prediction-band and descriptive smoker subgroup diagnostics.

**Important:** predicted charges are not insurance premiums or a filed rate. This dataset has aggregate charges only, so claim frequency and severity cannot be modelled separately. No expense provision, commission, reinsurance, capital cost, risk margin, tax, regulatory constraint, or credibility adjustment is included.

## Run

Place the supplied dataset at `data/insurance.csv` (the CSV is not committed; see `data/README.md`).

```bash
python -m pip install -r requirements.txt
python src/train.py --data data/insurance.csv --output artifacts
```

Outputs include `evaluation.json`, `calibration_by_predicted_band.csv`, `smoker_subgroup_diagnostics.csv`, `holdout_predictions.csv`, and serialized models.

## Method

- Remove exact duplicate records; validate that `charges` is strictly positive.
- Fixed 80/20 holdout (`random_state=42`).
- Fit preprocessing on training data only, with median numeric imputation, standardization, and one-hot categorical encoding.
- Benchmark: Gamma GLM with log link.
- Challenger: regularized XGBoost regressor.
- Report MAE, RMSE, R², mean prediction/actual and aggregate prediction-to-actual ratio.
- Calibration and subgroup diagnostics are descriptive, not fairness certification.

## Rebuild execution (local run)

Executed with the supplied CSV: 1,338 raw records, one exact duplicate removed, 1,069 training and 268 holdout records.

| Model | MAE | RMSE | R² | Aggregate predicted / actual |
|---|---:|---:|---:|---:|
| Gamma GLM benchmark | 7,612.14 | 11,237.41 | 0.3128 | 0.8408 |
| XGBoost challenger | 2,524.70 | 4,292.06 | 0.8997 | 1.0128 |

These results describe one random holdout only. They do not establish external validity, rate adequacy, or fairness. The aggregate ratio is a portfolio-level diagnostic, not proof of pricing adequacy.

## Validation and limitations

This is a small, single-dataset demonstration, not production underwriting. There is no temporal/external validation, causal inference, actuarial credibility analysis, formal fairness review, or regulatory review. The GLM is a simple benchmark and not a fully specified actuarial tariff.

## Original project and reproduction record

The recovered source archive contains four notebooks, a README and a LICENSE. The original notebook files are not yet included in this GitHub repository; their execution findings are summarized in `docs/original-reproduction.md`. The rebuild in `src/train.py` is separate from the original notebook implementation.
