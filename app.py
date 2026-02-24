import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Trader Behavior Dashboard", layout="wide")

st.title("📊 Hyperliquid Trader Behavior vs Market Sentiment")

st.markdown(
"""
This dashboard explores how Fear/Greed sentiment influences:
- Trader performance (PnL)
- Leverage behavior
- Trade frequency
- Long/Short bias
"""
)

# =====================================================
# Upload Files
# =====================================================

sentiment_file = st.file_uploader("Upload Fear/Greed Sentiment CSV", type="csv")
trades_file = st.file_uploader("Upload Trader Data CSV", type="csv")

if sentiment_file and trades_file:

    # =============================
    # Load Data
    # =============================

    sentiment = pd.read_csv(sentiment_file)
    sentiment.columns = sentiment.columns.str.lower()
    sentiment['date'] = pd.to_datetime(sentiment['date'])

    trades = pd.read_csv(trades_file)
    trades.columns = trades.columns.str.lower()
    trades['time'] = pd.to_datetime(trades['time'])
    trades['date'] = pd.to_datetime(trades['time'].dt.date)

    # Merge
    df = trades.merge(sentiment, on='date', how='left')

    st.subheader("Merged Dataset Overview")
    st.write("Shape:", df.shape)
    st.write("Missing Values:")
    st.dataframe(df.isnull().sum())

    # =====================================================
    # Performance Analysis
    # =====================================================

    st.subheader("📈 Performance: Fear vs Greed")

    performance = df.groupby('classification')['closedpnl'].agg(
        ['mean', 'median', 'std', 'count']
    ).reset_index()

    st.dataframe(performance)

    fig, ax = plt.subplots()
    ax.bar(performance['classification'], performance['mean'])
    ax.set_title("Average PnL by Sentiment")
    st.pyplot(fig)

    # =====================================================
    # Behavior Analysis
    # =====================================================

    st.subheader("🔄 Trade Frequency")

    trade_freq = df.groupby(['date', 'classification']).size().reset_index(name='trades')
    st.dataframe(trade_freq.head())

    st.subheader("📊 Average Leverage by Sentiment")

    leverage = df.groupby('classification')['leverage'].mean().reset_index()
    st.dataframe(leverage)

    fig2, ax2 = plt.subplots()
    ax2.bar(leverage['classification'], leverage['leverage'])
    ax2.set_title("Average Leverage by Sentiment")
    st.pyplot(fig2)

    st.subheader("⚖ Long/Short Ratio")

    side_counts = df.groupby(['classification', 'side']).size().unstack(fill_value=0)

    if 'BUY' in side_counts.columns and 'SELL' in side_counts.columns:
        side_counts['long_short_ratio'] = side_counts['BUY'] / side_counts['SELL']

    st.dataframe(side_counts)

    # =====================================================
    # Segmentation
    # =====================================================

    st.subheader("🧩 Trader Segmentation")

    account_stats = df.groupby('account').agg({
        'closedpnl': 'mean',
        'leverage': 'mean',
        'size': 'mean'
    }).reset_index()

    median_leverage = account_stats['leverage'].median()

    account_stats['segment'] = np.where(
        account_stats['leverage'] >= median_leverage,
        'High Leverage',
        'Low Leverage'
    )

    st.dataframe(account_stats.head())

    # =====================================================
    # Actionable Insights Section
    # =====================================================

    st.subheader("💡 Strategy Insights")

    st.markdown("""
    **Example Strategic Rules of Thumb:**
    
    1. During Fear days:
       - Reduce leverage exposure for high-leverage traders.
       - Favor smaller position sizes due to higher volatility.
    
    2. During Greed days:
       - Trend-following strategies perform better.
       - Long bias tends to dominate.
    
    3. High-leverage traders experience higher PnL volatility — risk controls are critical.
    """)

else:
    st.info("Upload both datasets to begin analysis.")