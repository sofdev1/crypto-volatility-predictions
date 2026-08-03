"""
data_loader.py
---------------
Loads historical OHLCV + market-cap cryptocurrency data.

Canonical schema used throughout the pipeline:
    date, symbol, open, high, low, close, volume, market_cap

This project ships with the real "Cryptocurrency Historical Prices" dataset
at data/raw/crypto_data.csv (55 coins, 2013-2022). Its original column
names (crypto_name, marketCap, timestamp, ...) are automatically mapped
onto the canonical schema via COLUMN_ALIASES, so similarly-shaped
downloads work without manual renaming.

If data/raw/crypto_data.csv is ever missing (e.g. a fresh clone without
the data file), this module falls back to generating a realistic synthetic
multi-coin OHLCV dataset so the rest of the pipeline is always runnable.
"""

import os
import numpy as np
import pandas as pd

RAW_DATA_PATH = os.path.join("data", "raw", "crypto_data.csv")
REQUIRED_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "market_cap"]


def _generate_synthetic_data(
    symbols=("BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "MATIC", "DOT"),
    start="2019-01-01",
    end="2024-12-31",
    seed=42,
) -> pd.DataFrame:
    """
    Generates a synthetic but realistic multi-cryptocurrency OHLCV dataset
    using geometric Brownian motion with volatility-regime switching, so the
    resulting series exhibits the heteroskedasticity real crypto markets show.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    frames = []

    base_prices = {
        "BTC": 4000, "ETH": 150, "SOL": 2, "ADA": 0.05,
        "XRP": 0.2, "DOGE": 0.002, "MATIC": 0.01, "DOT": 5,
    }

    for symbol in symbols:
        n = len(dates)
        price0 = base_prices.get(symbol, 1.0)

        # Regime-switching volatility (low/high vol regimes) to mimic
        # real volatility clustering seen in crypto markets.
        regime = np.zeros(n, dtype=int)
        state = 0
        for i in range(1, n):
            switch_prob = 0.02 if state == 0 else 0.05
            if rng.random() < switch_prob:
                state = 1 - state
            regime[i] = state

        base_vol = 0.02
        high_vol = 0.07
        daily_vol = np.where(regime == 0, base_vol, high_vol)

        drift = 0.0003
        returns = rng.normal(loc=drift, scale=daily_vol, size=n)
        shocks = rng.random(n) < 0.01
        returns[shocks] += rng.normal(0, 0.15, size=shocks.sum())

        log_prices = np.log(price0) + np.cumsum(returns)
        close = np.exp(log_prices)

        open_ = np.empty(n)
        open_[0] = price0
        open_[1:] = close[:-1] * (1 + rng.normal(0, 0.005, n - 1))

        intraday_range = np.abs(rng.normal(0, daily_vol, n)) + 0.001
        high = np.maximum(open_, close) * (1 + intraday_range)
        low = np.minimum(open_, close) * (1 - intraday_range)
        low = np.clip(low, 1e-8, None)

        base_volume = {
            "BTC": 2.5e10, "ETH": 1.2e10, "SOL": 1.5e9, "ADA": 4e8,
            "XRP": 9e8, "DOGE": 5e8, "MATIC": 3e8, "DOT": 3e8,
        }.get(symbol, 1e8)
        volume = base_volume * (1 + 3 * np.abs(returns)) * (1 + rng.normal(0, 0.3, n))
        volume = np.clip(volume, 1e5, None)

        circulating_supply = {
            "BTC": 19.6e6, "ETH": 120e6, "SOL": 460e6, "ADA": 35e9,
            "XRP": 55e9, "DOGE": 145e9, "MATIC": 9.3e9, "DOT": 1.4e9,
        }.get(symbol, 1e9)
        market_cap = close * circulating_supply

        df = pd.DataFrame({
            "date": dates,
            "symbol": symbol,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "market_cap": market_cap,
        })
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)

    # Inject some realistic missingness to exercise the preprocessing step
    missing_mask = rng.random(len(full)) < 0.005
    full.loc[missing_mask, ["volume", "market_cap"]] = np.nan

    return full.sort_values(["symbol", "date"]).reset_index(drop=True)


# Common alternate column names seen across Kaggle-style crypto datasets,
# mapped onto our canonical schema so a variety of real downloads work
# without any manual renaming.
COLUMN_ALIASES = {
    "crypto_name": "symbol",
    "name": "symbol",
    "coin": "symbol",
    "ticker": "symbol",
    "marketcap": "market_cap",
    "market_capitalization": "market_cap",
}


def load_raw_data(path: str = RAW_DATA_PATH, force_synthetic: bool = False) -> pd.DataFrame:
    """
    Loads the raw dataset from disk if present; otherwise generates a
    synthetic dataset with the same schema and saves it to `path` so
    subsequent runs are reproducible.
    """
    if not force_synthetic and os.path.exists(path):
        df = pd.read_csv(path)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.rename(columns=COLUMN_ALIASES)

        # Drop unnamed index columns and any extra columns we don't need
        drop_cols = [c for c in df.columns if c.startswith("unnamed")]
        df = df.drop(columns=drop_cols, errors="ignore")

        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Dataset at {path} is missing required columns: {missing}")

        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
        df["symbol"] = df["symbol"].astype(str).str.strip()
        df = df[REQUIRED_COLUMNS]
        return df

    print(f"[data_loader] No dataset found at '{path}'. Generating synthetic dataset instead.")
    df = _generate_synthetic_data()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[data_loader] Synthetic dataset saved to '{path}' ({len(df):,} rows).")
    return df


if __name__ == "__main__":
    data = load_raw_data()
    print(data.head())
    print(data.shape)
    print(data["symbol"].unique())
