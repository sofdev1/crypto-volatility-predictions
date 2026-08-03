# High-Level Design (HLD)
## Cryptocurrency Volatility Prediction

### 1. Overview
This system predicts near-term cryptocurrency price volatility from historical
OHLCV (Open, High, Low, Close, Volume) and market-capitalization data, so that
traders, risk managers, and platforms can anticipate periods of heightened
market instability and act proactively.

### 2. System Architecture

```
                ┌────────────────────┐
                │   Raw Data Source    │
                │ (Kaggle CSV / API)   │
                └─────────┬───────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Data Loader        │  src/data_loader.py
                │ (schema validation)  │
                └─────────┬───────────┘
                          │
                          ▼
                ┌────────────────────┐
                │  Preprocessing       │  src/preprocessing.py
                │ (clean, impute,      │
                │  scale)              │
                └─────────┬───────────┘
                          │
                          ▼
                ┌────────────────────┐
                │ Feature Engineering  │  src/feature_engineering.py
                │ (returns, SMA/EMA,   │
                │  Bollinger, ATR,     │
                │  RSI, liquidity,     │
                │  target volatility)  │
                └─────────┬───────────┘
                          │
             ┌────────────┴─────────────┐
             ▼                           ▼
   ┌───────────────────┐       ┌────────────────────┐
   │  EDA Module         │       │  Model Training      │
   │  src/eda.py          │       │  src/train_model.py   │
   │  (stats + plots)     │       │  (LR / RF / GBM +     │
   │                       │       │   tuning + eval)      │
   └───────────────────┘       └─────────┬──────────┘
                                          ▼
                                ┌────────────────────┐
                                │  Model Artifacts      │
                                │  models/*.joblib      │
                                └─────────┬──────────┘
                                          ▼
                                ┌────────────────────┐
                                │  Deployment (local)   │
                                │  app/streamlit_app.py │
                                └────────────────────┘
```

### 3. Components

| Component | Responsibility |
|---|---|
| Data Loader | Ingests raw CSV data (date, symbol, OHLCV, market cap); validates schema |
| Preprocessing | Handles missing values, removes duplicates, enforces OHLC consistency, scales features |
| Feature Engineering | Derives volatility target and predictive features (technical indicators + liquidity ratios) |
| EDA Module | Produces descriptive statistics, trend plots, correlation analysis |
| Model Training | Trains and hyperparameter-tunes multiple regressors; selects the best by RMSE |
| Deployment | Streamlit app for interactive, local testing of predictions |

### 4. Data Flow
Raw data → cleaned data → feature dataset → train/test split (time-based, per
coin) → scaled features → trained model → saved artifacts → served via the
Streamlit app.

### 5. Technology Stack
- **Language:** Python 3.10+
- **Data processing:** pandas, NumPy
- **Modeling:** scikit-learn (Linear Regression, Random Forest, Gradient Boosting)
- **Visualization:** matplotlib, seaborn
- **Deployment:** Streamlit
- **Persistence:** joblib

### 6. Non-Functional Considerations
- **No lookahead leakage:** target volatility is defined strictly using future
  returns relative to the feature timestamp, and train/test splits are
  chronological per coin.
- **Reproducibility:** a fixed random seed is used for synthetic data
  generation and model training.
- **Extensibility:** the repo ships with the real 55-coin dataset at
  `data/raw/crypto_data.csv`; it can be replaced with an updated export or
  additional coins with no code changes — the loader auto-maps common
  column-name variants (`crypto_name`, `marketCap`, etc.) onto the
  canonical schema.
