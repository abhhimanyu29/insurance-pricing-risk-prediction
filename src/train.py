#!/usr/bin/env python3
"""Reproducible medical-charge modelling demonstration; not a premium calculator."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "charges"

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df[FEATURES + [TARGET]].drop_duplicates().reset_index(drop=True)
    if df[TARGET].isna().any() or (df[TARGET] <= 0).any():
        raise ValueError("Target charges must be non-missing and strictly positive.")
    return df

def make_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUMERIC),
                              ("cat", categorical, CATEGORICAL)])

def metrics(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)),
            "mean_prediction": float(np.mean(pred)),
            "mean_actual": float(np.mean(y)),
            "aggregate_predicted_to_actual": float(np.sum(pred) / np.sum(y))}

def run(data_path: Path, output: Path):
    df = load_data(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    glm = Pipeline([("preprocess", make_preprocessor()),
                   ("model", GammaRegressor(alpha=1.0, max_iter=1000))])
    glm.fit(X_train, y_train)
    glm_pred = glm.predict(X_test)
    results = {"dataset": {"rows_after_exact_deduplication": len(df),
                           "train_rows": len(X_train), "test_rows": len(X_test),
                           "features": FEATURES, "target": TARGET,
                           "split": {"test_size": 0.2, "random_state": 42}},
               "gamma_glm": metrics(y_test, glm_pred)}
    predictions = pd.DataFrame({"actual_charges": y_test.to_numpy(),
                                "gamma_glm_prediction": glm_pred})
    challenger = None
    try:
        from xgboost import XGBRegressor
        challenger = Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", XGBRegressor(n_estimators=500, max_depth=3,
                learning_rate=0.03, subsample=0.85, colsample_bytree=0.85,
                reg_lambda=5.0, objective="reg:squarederror",
                random_state=42, n_jobs=1))
        ])
        challenger.fit(X_train, y_train)
        pred = challenger.predict(X_test)
        results["xgboost_challenger"] = metrics(y_test, pred)
        predictions["xgboost_prediction"] = pred
    except ImportError:
        results["xgboost_challenger"] = {"status": "not run; install xgboost"}
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "holdout_predictions.csv", index=False)
    if "xgboost_prediction" in predictions:
        predictions["predicted_band"] = pd.qcut(
            predictions["xgboost_prediction"], q=5, duplicates="drop").astype(str)
        predictions.groupby("predicted_band", observed=True).agg(
            records=("actual_charges", "size"),
            mean_actual=("actual_charges", "mean"),
            mean_predicted=("xgboost_prediction", "mean")
        ).reset_index().to_csv(output / "calibration_by_predicted_band.csv", index=False)
        subgroup = pd.DataFrame({"smoker": X_test["smoker"].to_numpy(),
            "actual": y_test.to_numpy(),
            "predicted": predictions["xgboost_prediction"].to_numpy()})
        rows = []
        for group, part in subgroup.groupby("smoker"):
            rows.append({"smoker": group, "records": len(part),
                "mean_actual": part.actual.mean(),
                "mean_predicted": part.predicted.mean(),
                "mae": mean_absolute_error(part.actual, part.predicted)})
        pd.DataFrame(rows).to_csv(output / "smoker_subgroup_diagnostics.csv", index=False)
    (output / "evaluation.json").write_text(json.dumps(results, indent=2))
    import joblib
    joblib.dump(glm, output / "gamma_glm.joblib")
    if challenger is not None:
        joblib.dump(challenger, output / "xgboost_challenger.joblib")
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(args.data, args.output), indent=2))

if __name__ == "__main__":
    main()
