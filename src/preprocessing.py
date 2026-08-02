"""
preprocessing.py
-----------------
Data cleaning & preprocessing:
  - Handle missing values
  - Ensure data consistency (types, ordering, duplicate removal, OHLC sanity)
  - Normalize / scale numerical features
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

NUMERIC_COLS = ["open", "high", "low", "close", "volume", "market_cap"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handles missing values and enforces data consistency."""
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date", "symbol"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # OHLC sanity: high must be >= max(open, close); low must be <= min(open, close)
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)

    # Missing value handling: per-symbol linear interpolation, then ffill/bfill edges
    filled_frames = []
    for symbol, g in df.groupby("symbol", group_keys=False):
        g = g.set_index("date")
        g[NUMERIC_COLS] = g[NUMERIC_COLS].interpolate(method="linear", limit_direction="both")
        g[NUMERIC_COLS] = g[NUMERIC_COLS].ffill().bfill()
        filled_frames.append(g.reset_index())
    df = pd.concat(filled_frames, ignore_index=True)

    df = df.dropna(subset=NUMERIC_COLS)

    for col in ["open", "high", "low", "close"]:
        df = df[df[col] > 0]
    df = df[df["volume"] >= 0]

    return df.reset_index(drop=True)


def scale_features(df: pd.DataFrame, feature_cols, scaler_path="models/scaler.joblib", fit=True):
    """
    Normalizes numerical features with StandardScaler.
    Saves/loads the fitted scaler so train/test and the deployed app
    use identical scaling.
    """
    df = df.copy()
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)

    if fit:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        df[feature_cols] = scaler.transform(df[feature_cols])

    return df, scaler


if __name__ == "__main__":
    from data_loader import load_raw_data

    raw = load_raw_data()
    cleaned = clean_data(raw)
    print("Missing values after cleaning:\n", cleaned[NUMERIC_COLS].isna().sum())
    print(cleaned.shape)
    os.makedirs("data/processed", exist_ok=True)
    cleaned.to_csv("data/processed/cleaned_data.csv", index=False)
    print("Saved cleaned data to data/processed/cleaned_data.csv")
