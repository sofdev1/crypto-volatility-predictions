"""
streamlit_app.py
-----------------
Local deployment / testing interface for the cryptocurrency volatility
prediction model, built with Streamlit as required by the project guidelines.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import load_raw_data
from preprocessing import clean_data, scale_features
from feature_engineering import build_feature_dataset, FEATURE_COLUMNS, TARGET_COLUMN

st.set_page_config(page_title="Crypto Volatility Predictor", layout="wide")

MODEL_PATH = "models/best_model.joblib"
SCALER_PATH = "models/scaler.joblib"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    return model


@st.cache_data
def load_data():
    raw = load_raw_data()
    cleaned = clean_data(raw)
    features = build_feature_dataset(cleaned)
    return features


def main():
    st.title("📈 Cryptocurrency Volatility Prediction")
    st.caption("Forecasts near-term realized volatility from OHLCV market data.")

    if not os.path.exists(MODEL_PATH):
        st.error(
            "No trained model found. Run `python src/train_model.py` first "
            "to train and save a model to `models/best_model.joblib`."
        )
        return

    model = load_artifacts()
    features_df = load_data()

    symbols = sorted(features_df["symbol"].unique())
    col1, col2 = st.columns([1, 3])

    with col1:
        symbol = st.selectbox("Select cryptocurrency", symbols)
        sub = features_df[features_df["symbol"] == symbol].sort_values("date")
        min_d, max_d = sub["date"].min().date(), sub["date"].max().date()
        selected_date = st.date_input(
            "Select date", value=max_d, min_value=min_d, max_value=max_d
        )

    row = sub[sub["date"] == pd.Timestamp(selected_date)]
    if row.empty:
        st.warning("No data for that exact date — pick another date.")
        return

    scaled_row, _ = scale_features(row, FEATURE_COLUMNS, scaler_path=SCALER_PATH, fit=False)
    prediction = model.predict(scaled_row[FEATURE_COLUMNS])[0]
    actual = row[TARGET_COLUMN].values[0]

    with col2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted forward volatility", f"{prediction:.4f}")
        m2.metric("Actual (realized) volatility", f"{actual:.4f}")
        m3.metric("Close price", f"${row['close'].values[0]:,.2f}")

        if prediction > sub[TARGET_COLUMN].quantile(0.75):
            st.warning("⚠️ Elevated volatility predicted — heightened risk period.")
        else:
            st.success("✅ Volatility predicted within normal range.")

    st.subheader(f"{symbol}: Volatility over time")
    st.line_chart(sub.set_index("date")[TARGET_COLUMN])

    st.subheader(f"{symbol}: Closing price")
    st.line_chart(sub.set_index("date")["close"])

    with st.expander("View feature values used for this prediction"):
        st.dataframe(row[["date", "symbol"] + FEATURE_COLUMNS + [TARGET_COLUMN]])


if __name__ == "__main__":
    main()
