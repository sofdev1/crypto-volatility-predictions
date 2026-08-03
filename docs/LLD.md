# Low-Level Design (LLD)
## Cryptocurrency Volatility Prediction

### 1. Module: `src/data_loader.py`
- **`load_raw_data(path, force_synthetic=False)`**
  - Reads `data/raw/crypto_data.csv` (the real 55-coin, 2013–2022
    Cryptocurrency Historical Prices dataset ships with this repo at that
    path).
  - Normalizes column names via `COLUMN_ALIASES` (e.g. `crypto_name` →
    `symbol`, `marketCap` → `market_cap`) and drops stray index columns, so
    the raw Kaggle-style export works with zero manual editing.
  - Validates the resulting columns against
    `[date, symbol, open, high, low, close, volume, market_cap]` and raises
    a clear `ValueError` listing anything still missing.
  - If the file is absent (e.g. a fresh clone without the data file), falls
    back to `_generate_synthetic_data()` — a reproducible synthetic dataset
    (regime-switching volatility model across 8 coins, 2019–2024) — so the
    pipeline is always runnable.

### 2. Module: `src/preprocessing.py`
- **`clean_data(df)`**
  - Casts `date` to datetime; drops duplicate `(date, symbol)` rows.
  - Enforces OHLC consistency: `high = max(open, high, close)`, `low = min(open, low, close)`.
  - Missing values: per-symbol linear interpolation on the time index, then
    forward/backward fill for any remaining edge gaps.
  - Drops rows with non-positive prices or negative volume (data errors).
- **`scale_features(df, feature_cols, scaler_path, fit)`**
  - Fits (train) or loads (test/inference) a `StandardScaler`, persisted to
    `models/scaler.joblib` so training and deployment use identical scaling.

### 3. Module: `src/feature_engineering.py`
| Function | Output feature(s) |
|---|---|
| `add_returns` | `log_return` — daily log return |
| `add_realized_volatility` | `volatility_7d` — rolling 7-day std of log returns |
| `add_moving_averages` | `sma_{7,14,30}`, `ema_{7,14,30}` |
| `add_bollinger_bands` | `bb_mid`, `bb_upper`, `bb_lower`, `bb_width` (20-day, 2σ) |
| `add_atr` | `true_range`, `atr_14` — Average True Range |
| `add_rsi` | `rsi_14` — Relative Strength Index |
| `add_liquidity_features` | `volume_to_marketcap`, `daily_range_pct`, `volume_change_pct` |
| `add_target` | `target_volatility` — realized volatility over the next 7 days, shifted forward 1 day (forecast target, no leakage) |

- **`build_feature_dataset(df)`** chains all of the above and drops rows with
  NaNs introduced by rolling windows.
- `FEATURE_COLUMNS` (14 features) and `TARGET_COLUMN` are exported constants
  used consistently by training and the app.

### 4. Module: `src/eda.py`
- **`run_eda(df, feature_cols, target_col)`**
  - Writes `reports/descriptive_stats.csv` (summary statistics).
  - Writes 5 plots to `reports/figures/`: price trends (log scale), target
    volatility distribution, volatility-over-time for a sample coin,
    feature correlation heatmap, volatility-by-symbol boxplot.
  - Writes `reports/eda_summary.md` with headline stats and the top
    5 features by absolute correlation with the target.

### 5. Module: `src/train_model.py`
- **`time_based_split(df, test_frac=0.2)`**: per-symbol chronological split
  (last 20% of each coin's timeline held out) — avoids shuffling across time.
- **Models trained:**
  1. `LinearRegression` — baseline, no tuning.
  2. `RandomForestRegressor` — tuned via `RandomizedSearchCV` (10 iterations)
     over `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`,
     scored on `neg_root_mean_squared_error` with `TimeSeriesSplit(n_splits=4)`.
  3. `GradientBoostingRegressor` — tuned the same way over `n_estimators`,
     `max_depth`, `learning_rate`, `subsample`.
- **`evaluate(model, X_test, y_test)`**: computes RMSE, MAE, R².
- Best model selected by lowest test RMSE; saved to
  `models/best_model.joblib`, with `models/feature_columns.joblib` and
  `models/model_metadata.json` (chosen model + all metrics/best params).
- Writes `reports/model_evaluation.md` (comparison table).

### 6. Module: `app/streamlit_app.py`
- Loads the trained model and scaler; loads/derives the feature dataset
  (cached via `st.cache_resource` / `st.cache_data`).
- UI: coin selector, date picker → shows predicted vs. actual forward
  volatility, current close price, a risk-level badge (elevated volatility if
  prediction exceeds the coin's 75th percentile), and line charts of
  volatility and price history. An expander shows the raw feature row used
  for the prediction, for transparency/debugging.

### 7. Error Handling
- Schema validation raises `ValueError` with the missing columns listed.
- The Streamlit app checks for the trained model file and shows an
  actionable message if `train_model.py` hasn't been run yet.
- Division-by-zero guards (`.replace(0, np.nan)`) on ratio features
  (`volume_to_marketcap`, RSI).
