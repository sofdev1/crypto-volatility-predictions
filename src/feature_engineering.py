"""
feature_engineering.py
-----------------------
Builds the modeling dataset:
  - Target variable: forward-looking realized volatility (no lookahead leak)
  - Moving averages (SMA/EMA)
  - Rolling volatility (multiple windows)
  - Liquidity ratios (volume / market cap)
  - Technical indicators: Bollinger Bands, ATR, RSI
"""

import numpy as np
import pandas as pd

VOL_WINDOW = 7          # window (days) used to compute realized volatility
TARGET_HORIZON = 1      # predict next-day forward volatility


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_return"] = df.groupby("symbol")["close"].transform(
        lambda x: np.log(x / x.shift(1))
    )
    return df


def add_realized_volatility(df: pd.DataFrame, window=VOL_WINDOW) -> pd.DataFrame:
    df = df.copy()
    df[f"volatility_{window}d"] = df.groupby("symbol")["log_return"].transform(
        lambda x: x.rolling(window).std()
    )
    return df


def add_moving_averages(df: pd.DataFrame, windows=(7, 14, 30)) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        df[f"sma_{w}"] = df.groupby("symbol")["close"].transform(lambda x: x.rolling(w).mean())
        df[f"ema_{w}"] = df.groupby("symbol")["close"].transform(lambda x: x.ewm(span=w, adjust=False).mean())
    return df


def add_bollinger_bands(df: pd.DataFrame, window=20, num_std=2) -> pd.DataFrame:
    df = df.copy()
    mid = df.groupby("symbol")["close"].transform(lambda x: x.rolling(window).mean())
    std = df.groupby("symbol")["close"].transform(lambda x: x.rolling(window).std())
    df["bb_mid"] = mid
    df["bb_upper"] = mid + num_std * std
    df["bb_lower"] = mid - num_std * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    return df


def add_atr(df: pd.DataFrame, window=14) -> pd.DataFrame:
    """Average True Range — a classic volatility indicator."""
    df = df.copy()
    prev_close = df.groupby("symbol")["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["true_range"] = tr
    df[f"atr_{window}"] = df.groupby("symbol")["true_range"].transform(lambda x: x.rolling(window).mean())
    return df


def add_rsi(df: pd.DataFrame, window=14) -> pd.DataFrame:
    df = df.copy()

    def _rsi(close):
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window).mean()
        avg_loss = loss.rolling(window).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    df[f"rsi_{window}"] = df.groupby("symbol")["close"].transform(_rsi)
    return df


def add_liquidity_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["volume_to_marketcap"] = df["volume"] / df["market_cap"].replace(0, np.nan)
    df["daily_range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["volume_change_pct"] = df.groupby("symbol")["volume"].transform(lambda x: x.pct_change())
    return df


def add_target(df: pd.DataFrame, window=VOL_WINDOW, horizon=TARGET_HORIZON) -> pd.DataFrame:
    """
    Target = realized volatility over the NEXT `window` days, shifted so
    that at time t we predict volatility for [t+horizon, t+horizon+window].
    This makes it a genuine forecasting problem (no lookahead leak).
    """
    df = df.copy()
    future_vol = df.groupby("symbol")["log_return"].transform(
        lambda x: x.rolling(window).std().shift(-(window + horizon - 1))
    )
    df["target_volatility"] = future_vol
    return df


def build_feature_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = add_returns(df)
    df = add_realized_volatility(df)
    df = add_moving_averages(df)
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_rsi(df)
    df = add_liquidity_features(df)
    df = add_target(df)
    # Ratio-based features (e.g. pct_change/division from a zero-volume or
    # zero-market-cap day, which occurs in real early-history data) can
    # produce +/-inf; treat those the same as missing values.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLUMNS = [
    "log_return", "volatility_7d",
    "sma_7", "ema_7", "sma_14", "ema_14", "sma_30", "ema_30",
    "bb_width", "atr_14", "rsi_14",
    "volume_to_marketcap", "daily_range_pct", "volume_change_pct",
]

TARGET_COLUMN = "target_volatility"


if __name__ == "__main__":
    from data_loader import load_raw_data
    from preprocessing import clean_data

    raw = load_raw_data()
    cleaned = clean_data(raw)
    features = build_feature_dataset(cleaned)
    print(features[["date", "symbol"] + FEATURE_COLUMNS + [TARGET_COLUMN]].head())
    print("Feature dataset shape:", features.shape)
    features.to_csv("data/processed/feature_dataset.csv", index=False)
    print("Saved to data/processed/feature_dataset.csv")
