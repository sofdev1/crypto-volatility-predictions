# Pipeline Architecture
## Cryptocurrency Volatility Prediction

### End-to-End Data Flow

1. **Ingestion** (`src/data_loader.py`)
   `data/raw/crypto_data.csv` → validated DataFrame
   *(schema: date, symbol, open, high, low, close, volume, market_cap)*

2. **Preprocessing** (`src/preprocessing.py`)
   Raw DataFrame → duplicate removal → OHLC consistency fix → per-symbol
   missing-value interpolation → outlier row removal → `data/processed/cleaned_data.csv`

3. **Feature Engineering** (`src/feature_engineering.py`)
   Cleaned data → log returns → rolling volatility → moving averages
   (SMA/EMA) → Bollinger Bands → ATR → RSI → liquidity ratios → forward
   volatility target → `data/processed/feature_dataset.csv`

4. **Exploratory Data Analysis** (`src/eda.py`)
   Feature dataset → descriptive stats + 5 diagnostic plots →
   `reports/` and `reports/figures/`

5. **Train/Test Split** (`src/train_model.py :: time_based_split`)
   Feature dataset → chronological 80/20 split **per coin** (prevents
   leakage across the split and preserves each coin's full history shape)

6. **Scaling** (`src/preprocessing.py :: scale_features`)
   Train features → fit `StandardScaler` → `models/scaler.joblib`
   Test features → transform using the fitted scaler (no leakage)

7. **Model Training & Tuning** (`src/train_model.py`)
   Scaled train set → `TimeSeriesSplit(4)` cross-validated
   `RandomizedSearchCV` for Random Forest and Gradient Boosting; Linear
   Regression trained as a baseline → 3 candidate models

8. **Evaluation** (`src/train_model.py :: evaluate`)
   All 3 models scored on the held-out test set (RMSE, MAE, R²) →
   best model selected by lowest RMSE → `reports/model_evaluation.md`

9. **Persistence**
   Best model → `models/best_model.joblib`
   Feature column order → `models/feature_columns.joblib`
   Metadata (chosen model, all metrics, tuned hyperparameters) →
   `models/model_metadata.json`

10. **Deployment** (`app/streamlit_app.py`)
    Loads `models/best_model.joblib` + `models/scaler.joblib` → serves
    interactive predictions per coin/date through a local Streamlit UI.

### Design Principles Applied
- **No lookahead leakage:** the target is defined using strictly future
  returns; scaling is fit on train only; splits are chronological.
- **Reproducibility:** fixed random seeds throughout (data generation,
  model training, search CV).
- **Separation of concerns:** each pipeline stage is an independent,
  testable module with a single responsibility, runnable standalone
  (`python src/<module>.py`) or as part of the full pipeline.
- **Swappable data source:** the pipeline is agnostic to whether
  `data/raw/crypto_data.csv` is the shipped real dataset, an updated
  export, or the built-in synthetic generator fallback — same downstream
  code path either way, with column-alias normalization handling common
  schema variants automatically.
