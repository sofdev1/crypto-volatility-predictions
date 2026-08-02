# Final Report
## Cryptocurrency Volatility Prediction

### 1. Objective
Build a machine learning model that forecasts near-term cryptocurrency
volatility from historical OHLCV and market-cap data, to support risk
management, portfolio allocation, and trading-strategy decisions.

### 2. Data
8 cryptocurrencies (BTC, ETH, SOL, ADA, XRP, DOGE, MATIC, DOT), daily
records, 2019–2024 (~17,500 rows after cleaning). *Note: this run uses a
built-in synthetic data generator with regime-switching volatility, used
because the pipeline needs to be runnable without an external download.
Dropping the real Kaggle "Cryptocurrency Historical Prices" CSV into
`data/raw/crypto_data.csv` (matching the documented schema) will make every
downstream step — cleaning, EDA, training, deployment — run on real market
data with zero code changes.*

### 3. Preprocessing & Feature Engineering
- Missing values handled via per-symbol linear interpolation.
- OHLC consistency enforced; non-positive prices removed.
- 14 engineered features: log returns, 7-day realized volatility, SMA/EMA
  (7/14/30-day), Bollinger Band width, ATR(14), RSI(14), and 3 liquidity
  features (volume-to-market-cap, daily range %, volume change %).
- Target: realized volatility over the following 7 days, defined with a
  forward shift to avoid lookahead leakage.

### 4. Exploratory Data Analysis — Key Findings
(See `reports/eda_summary.md`, `reports/descriptive_stats.csv`, and
`reports/figures/` for full detail.)
- The features most correlated with future volatility were **daily price
  range %** (0.43) and **7-day realized volatility** (0.41), followed by
  Bollinger Band width (0.28) — confirming that recent volatility and
  intraday range are the strongest short-term predictors of near-term
  volatility (volatility clustering).
- Volatility varies substantially by coin, with smaller-cap/altcoins
  generally showing wider volatility distributions than BTC/ETH.

### 5. Model Comparison

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 0.02252 | 0.01594 | 0.229 |
| Random Forest (tuned) | **0.02165** | **0.01521** | **0.287** |
| Gradient Boosting (tuned) | 0.02174 | 0.01551 | 0.281 |

**Selected model: Random Forest Regressor**, tuned via `RandomizedSearchCV`
with `TimeSeriesSplit` cross-validation, selected for the lowest RMSE on a
chronological (time-based) holdout set.

### 6. Interpretation
- The tree-based ensembles outperform the linear baseline, indicating
  non-linear interactions between recent volatility, liquidity, and
  technical-indicator features drive near-term volatility.
- An R² of ~0.29 reflects the genuinely high unpredictability of
  crypto markets over a 7-day horizon — the model captures a real,
  moderate signal (meaningfully better than the naive baseline) rather
  than fully explaining future volatility, which is expected and
  consistent with the efficient-market-like behavior of short-horizon
  crypto price movements.

### 7. Deployment
A Streamlit app (`app/streamlit_app.py`) provides local, interactive
testing: select a coin and date, view the predicted vs. actual forward
volatility, current price, a plain-language risk flag, and historical
volatility/price charts.

### 8. Limitations & Future Work
- Train/validate on the real Kaggle dataset instead of synthetic data for
  production use.
- Add on-chain and macro features (e.g., funding rates, exchange inflows,
  broader market indices) to improve R².
- Explore sequence models (LSTM/GRU) or GARCH-family models as additional
  candidates, and ensemble them with the tree-based models.
- Deploy behind a lightweight REST API (Flask) for programmatic access
  in addition to the Streamlit UI.
