# Cryptocurrency Volatility Prediction — Final Report

## 1. Project Overview

This project builds a supervised regression pipeline to predict short-term cryptocurrency price volatility using historical OHLCV (open, high, low, close, volume) and market capitalization data. The goal is to estimate a forward-looking `target_volatility` measure from engineered technical features, enabling risk-aware decision support for trading or portfolio management.

## 2. Dataset

- **Source:** Real historical cryptocurrency price data
- **Coverage:** 55 coins/symbols
- **Date range:** 2013-12-28 to 2022-09-12
- **Rows:** 68,261
- **Raw fields:** `open`, `high`, `low`, `close`, `volume`, `market_cap`
- **Target:** `target_volatility`

### 2.1 Descriptive Statistics

| Field | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| Open | 903.45 | 5,385.04 | 2.8e-06 | 0.159 | 1.530 | 28.680 | 67,549.74 |
| High | 930.37 | 5,556.82 | 6.23e-06 | 0.168 | 1.614 | 30.064 | 162,188.26 |
| Low | 876.46 | 5,228.42 | 2.8e-06 | 0.151 | 1.449 | 27.324 | 66,458.72 |
| Close | 904.52 | 5,388.97 | 5.88e-06 | 0.160 | 1.535 | 28.739 | 67,566.83 |
| Volume | 2.35B | 9.92B | 491.09 | 11.82M | 132.66M | 766.31M | 350.97B |
| Market Cap | 15.64B | 77.35B | 841,666 | 247.36M | 1.47B | 5.58B | 1,274.83B |
| Target Volatility | 0.0550 | 0.0527 | 0.0 | 0.0279 | 0.0464 | 0.0712 | 3.195 |

The extreme range in price, volume, and market cap (spanning micro-cap tokens to BTC/ETH-scale assets) reflects the diversity of the 55-coin universe, and motivates scale-normalized features (e.g., ratios, percentage changes) over raw price levels.

### 2.2 Feature Correlation with Target

The top features by correlation with `target_volatility`:

| Feature | Correlation |
|---|---|
| bb_width (Bollinger Band width) | 0.362 |
| volatility_7d (7-day rolling volatility) | 0.355 |
| daily_range_pct (daily high-low range %) | 0.345 |
| volume_to_marketcap | 0.090 |
| rsi_14 (14-day RSI) | 0.050 |

Volatility- and range-based technical indicators dominate as predictors, while momentum (RSI) and liquidity (volume/market cap) features contribute comparatively little linear signal.

## 3. Feature Engineering

Raw OHLCV and market cap fields were transformed into technical indicators designed to capture short-term price dynamics, including:
- Rolling volatility windows (e.g., `volatility_7d`)
- Bollinger Band width (`bb_width`)
- Daily high-low range as a percentage of price (`daily_range_pct`)
- Volume normalized by market capitalization (`volume_to_marketcap`)
- Relative Strength Index (`rsi_14`)

The feature pipeline includes column-alias mapping (to normalize inconsistent source column names) and infinity-guarding (to handle division-based features on near-zero denominators, common with micro-cap tokens).

## 4. Modeling Approach

Three regression models were trained and evaluated on a **time-based holdout split** (rather than random split, to avoid lookahead bias inherent in financial time series):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 0.07907 | 0.02678 | 0.0856 |
| Gradient Boosting | 0.07885 | 0.02443 | 0.0908 |
| **Random Forest** | **0.07882** | 0.02465 | **0.0915** |

**Selected model: Random Forest**, chosen for the lowest RMSE on the holdout set.

**Best hyperparameters (Random Forest):**
- `n_estimators`: 150
- `min_samples_leaf`: 1
- `max_features`: sqrt
- `max_depth`: None (unrestricted)

## 5. Results & Interpretation

- All three models achieve broadly similar performance, with Random Forest and Gradient Boosting edging out Linear Regression on both RMSE and R².
- The R² values (~0.09–0.09) indicate the models explain only a modest share of variance in future volatility — expected given the inherently noisy, near-random-walk nature of short-term crypto price movements.
- MAE (~0.024–0.027) is small relative to the target's mean (0.055) and standard deviation (0.053), suggesting the model captures the general volatility level reasonably well even though it struggles to explain fine-grained variance.
- The dominance of volatility/range-based features (bb_width, volatility_7d, daily_range_pct) over momentum/liquidity features suggests **recent realized volatility is the strongest available predictor of near-term future volatility** — consistent with volatility clustering, a well-documented phenomenon in financial time series.

## 6. Limitations

- Low R² indicates substantial unexplained variance; the model should not be used as a sole basis for trading decisions.
- Time-based split reduces lookahead bias but a single train/test split may not capture regime changes (e.g., 2013 vs. 2022 market conditions differ substantially).
- Extreme value ranges (esp. market cap, volume) may benefit from additional scaling/winsorization.
- No macro or on-chain features were included; incorporating these could improve explanatory power.

## 7. Next Steps

- Walk-forward/rolling-window cross-validation to test robustness across market regimes
- Feature expansion: on-chain metrics, macro indicators (e.g., BTC dominance, DXY), sentiment data
- Hyperparameter search beyond current grid (e.g., deeper GBM tuning, XGBoost/LightGBM)
- Model interpretability (SHAP) to better explain per-prediction feature contributions
- Backtesting the volatility predictions in a downstream trading/risk strategy to assess practical utility

---
*Model artifacts, evaluation metrics, and metadata are available in `models/` and `reports/model_evaluation.md`.*
