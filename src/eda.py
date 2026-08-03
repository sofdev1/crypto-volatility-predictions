"""
eda.py
------
Exploratory Data Analysis: dataset statistics, trends, and correlations.
Generates plots into reports/figures/ and a text summary into reports/eda_summary.md
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

FIG_DIR = "reports/figures"


def run_eda(df: pd.DataFrame, feature_cols, target_col):
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_style("whitegrid")

    summary_lines = []
    summary_lines.append("# Exploratory Data Analysis Summary\n")
    summary_lines.append(f"- Rows: {len(df):,}\n- Symbols: {df['symbol'].nunique()}\n"
                          f"- Date range: {df['date'].min().date()} to {df['date'].max().date()}\n")

    # 1. Descriptive statistics
    desc = df[["open", "high", "low", "close", "volume", "market_cap", target_col]].describe()
    desc.to_csv(os.path.join(FIG_DIR, "..", "descriptive_stats.csv"))
    summary_lines.append("## Descriptive statistics saved to reports/descriptive_stats.csv\n")

    # 2. Closing price trend per symbol
    plt.figure(figsize=(12, 6))
    for symbol, g in df.groupby("symbol"):
        plt.plot(g["date"], g["close"], label=symbol)
    plt.yscale("log")
    plt.title("Closing Price Trends by Cryptocurrency (log scale)")
    plt.xlabel("Date")
    plt.ylabel("Close Price (log)")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "price_trends.png"), dpi=120)
    plt.close()

    # 3. Volatility distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(df[target_col], bins=60, kde=True)
    plt.title("Distribution of Target Volatility")
    plt.xlabel("Forward realized volatility")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "volatility_distribution.png"), dpi=120)
    plt.close()

    # 4. Volatility over time (Bitcoin as example, else first symbol)
    preferred = ["Bitcoin", "BTC", "btc"]
    symbols_available = df["symbol"].unique()
    example_symbol = next((s for s in preferred if s in symbols_available), symbols_available[0])
    sub = df[df["symbol"] == example_symbol]
    plt.figure(figsize=(12, 5))
    plt.plot(sub["date"], sub[target_col])
    plt.title(f"{example_symbol}: Forward Volatility Over Time")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"volatility_over_time_{example_symbol}.png"), dpi=120)
    plt.close()

    # 5. Correlation heatmap
    plt.figure(figsize=(11, 9))
    corr = df[feature_cols + [target_col]].corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"), dpi=120)
    plt.close()

    # 6. Volatility by symbol (boxplot)
    plt.figure(figsize=(12, 6))
    order = df.groupby("symbol")[target_col].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="symbol", y=target_col, order=order)
    plt.title("Volatility Distribution by Cryptocurrency")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "volatility_by_symbol.png"), dpi=120)
    plt.close()

    top_corr = corr[target_col].drop(target_col).abs().sort_values(ascending=False).head(5)
    summary_lines.append("## Top 5 features correlated with target volatility\n")
    for feat, val in top_corr.items():
        summary_lines.append(f"- {feat}: {val:.3f}\n")

    with open(os.path.join(FIG_DIR, "..", "eda_summary.md"), "w") as f:
        f.writelines(summary_lines)

    print("EDA complete. Figures saved to reports/figures/, summary saved to reports/eda_summary.md")


if __name__ == "__main__":
    from data_loader import load_raw_data
    from preprocessing import clean_data
    from feature_engineering import build_feature_dataset, FEATURE_COLUMNS, TARGET_COLUMN

    raw = load_raw_data()
    cleaned = clean_data(raw)
    features = build_feature_dataset(cleaned)
    run_eda(features, FEATURE_COLUMNS, TARGET_COLUMN)
