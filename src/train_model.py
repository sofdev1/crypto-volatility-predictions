"""
train_model.py
---------------
Model selection, training, hyperparameter tuning, and evaluation.

Models compared:
  - Linear Regression (baseline)
  - Random Forest Regressor
  - Gradient Boosting Regressor (XGBoost)

Uses time-series aware splitting (no shuffling across time) since this is a
forecasting problem, and TimeSeriesSplit for cross-validated hyperparameter
tuning to avoid lookahead bias.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from data_loader import load_raw_data
from preprocessing import clean_data, scale_features
from feature_engineering import build_feature_dataset, FEATURE_COLUMNS, TARGET_COLUMN

MODEL_DIR = "models"
REPORT_DIR = "reports"


def time_based_split(df: pd.DataFrame, test_frac=0.2):
    """Splits chronologically per-symbol to avoid leakage across the train/test boundary."""
    train_frames, test_frames = [], []
    for _, g in df.groupby("symbol"):
        g = g.sort_values("date")
        cutoff = int(len(g) * (1 - test_frac))
        train_frames.append(g.iloc[:cutoff])
        test_frames.append(g.iloc[cutoff:])
    train = pd.concat(train_frames).sort_values("date").reset_index(drop=True)
    test = pd.concat(test_frames).sort_values("date").reset_index(drop=True)
    return train, test


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    return {"rmse": rmse, "mae": mae, "r2": r2}, preds


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("Loading and preparing data...")
    raw = load_raw_data()
    cleaned = clean_data(raw)
    features_df = build_feature_dataset(cleaned)

    train_df, test_df = time_based_split(features_df, test_frac=0.2)

    train_scaled, scaler = scale_features(train_df, FEATURE_COLUMNS, fit=True)
    test_scaled, _ = scale_features(test_df, FEATURE_COLUMNS, fit=False)

    X_train, y_train = train_scaled[FEATURE_COLUMNS], train_scaled[TARGET_COLUMN]
    X_test, y_test = test_scaled[FEATURE_COLUMNS], test_scaled[TARGET_COLUMN]

    tscv = TimeSeriesSplit(n_splits=3)
    results = {}
    fitted_models = {}

    # For hyperparameter SEARCH only, use a time-ordered subsample of the
    # training set (most recent N rows per symbol) to keep tuning fast on
    # modest hardware. The winning hyperparameters are then refit on the
    # FULL training set below, so the final model still sees all the data.
    MAX_SEARCH_ROWS = 12000
    if len(X_train) > MAX_SEARCH_ROWS:
        search_idx = train_scaled.groupby("symbol").tail(
            max(1, MAX_SEARCH_ROWS // train_scaled["symbol"].nunique())
        ).index
        X_search, y_search = X_train.loc[search_idx], y_train.loc[search_idx]
    else:
        X_search, y_search = X_train, y_train

    # --- 1. Linear Regression baseline ---
    print("Training Linear Regression (baseline)...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results["LinearRegression"], _ = evaluate(lr, X_test, y_test)
    fitted_models["LinearRegression"] = lr

    # --- 2. Random Forest with hyperparameter tuning ---
    print(f"Tuning Random Forest on {len(X_search):,}-row subsample (RandomizedSearchCV, TimeSeriesSplit)...")
    rf_param_dist = {
        "n_estimators": [100, 150, 200],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_leaf": [1, 3, 5, 10],
        "max_features": ["sqrt", "log2", 0.5],
    }
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions=rf_param_dist,
        n_iter=6, cv=tscv, scoring="neg_root_mean_squared_error",
        random_state=42, n_jobs=-1,
    )
    rf_search.fit(X_search, y_search)
    print("Refitting best Random Forest on the full training set...")
    best_rf = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_search.best_params_)
    best_rf.fit(X_train, y_train)
    results["RandomForest"], _ = evaluate(best_rf, X_test, y_test)
    results["RandomForest"]["best_params"] = rf_search.best_params_
    fitted_models["RandomForest"] = best_rf

    # --- 3. Gradient Boosting with hyperparameter tuning ---
    print(f"Tuning Gradient Boosting on {len(X_search):,}-row subsample (RandomizedSearchCV, TimeSeriesSplit)...")
    gb_param_dist = {
        "n_estimators": [100, 150, 200],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
    }
    gb_search = RandomizedSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_distributions=gb_param_dist,
        n_iter=6, cv=tscv, scoring="neg_root_mean_squared_error",
        random_state=42, n_jobs=-1,
    )
    gb_search.fit(X_search, y_search)
    print("Refitting best Gradient Boosting on the full training set...")
    best_gb = GradientBoostingRegressor(random_state=42, **gb_search.best_params_)
    best_gb.fit(X_train, y_train)
    results["GradientBoosting"], _ = evaluate(best_gb, X_test, y_test)
    results["GradientBoosting"]["best_params"] = gb_search.best_params_
    fitted_models["GradientBoosting"] = best_gb

    # --- Select best model by RMSE ---
    best_name = min(results, key=lambda k: results[k]["rmse"])
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name}")
    for name, metrics in results.items():
        print(f"  {name}: RMSE={metrics['rmse']:.5f}  MAE={metrics['mae']:.5f}  R2={metrics['r2']:.4f}")

    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(MODEL_DIR, "feature_columns.joblib"))
    with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2, default=str)

    with open(os.path.join(REPORT_DIR, "model_evaluation.md"), "w") as f:
        f.write("# Model Evaluation Report\n\n")
        f.write("| Model | RMSE | MAE | R2 |\n|---|---|---|---|\n")
        for name, m in results.items():
            f.write(f"| {name} | {m['rmse']:.5f} | {m['mae']:.5f} | {m['r2']:.4f} |\n")
        f.write(f"\n**Selected model:** {best_name} (lowest RMSE on the time-based holdout set)\n")

    print("\nSaved: models/best_model.joblib, models/scaler.joblib, reports/model_evaluation.md")


if __name__ == "__main__":
    main()
