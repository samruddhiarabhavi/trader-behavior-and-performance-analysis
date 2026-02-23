import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# -----------------------------
# 1. LOAD DATA
# -----------------------------

sentiment = pd.read_csv("data/fear_greed_index.csv")
trades = pd.read_csv("data/historical_data.csv.csv")

print("Sentiment Shape:", sentiment.shape)
print("Trades Shape:", trades.shape)

print("\nMissing Values:\n", trades.isnull().sum())
print("\nDuplicate Rows:", trades.duplicated().sum())

# -----------------------------
# 2. DATE ALIGNMENT
# -----------------------------

trades['time'] = pd.to_datetime(trades['time'])
sentiment['Date'] = pd.to_datetime(sentiment['Date'])

trades['date'] = trades['time'].dt.date
sentiment['date'] = sentiment['Date'].dt.date

merged = trades.merge(
    sentiment[['date', 'Classification']],
    on='date',
    how='left'
)

# -----------------------------
# 3. METRICS
# -----------------------------

merged['win'] = merged['closedPnL'] > 0

# Performance by Sentiment
performance = merged.groupby('Classification').agg(
    avg_pnl=('closedPnL', 'mean'),
    total_pnl=('closedPnL', 'sum'),
    win_rate=('win', 'mean'),
    avg_leverage=('leverage', 'mean'),
    avg_size=('size', 'mean'),
    trades=('account', 'count')
).reset_index()

print("\nPerformance by Sentiment\n", performance)

# -----------------------------
# 4. SEGMENTATION
# -----------------------------

# Leverage Segment
lev_threshold = merged['leverage'].median()
merged['lev_segment'] = np.where(
    merged['leverage'] > lev_threshold,
    "High",
    "Low"
)

# Account Performance
account_perf = merged.groupby('account').agg(
    total_pnl=('closedPnL', 'sum'),
    win_rate=('win', 'mean'),
    avg_leverage=('leverage','mean'),
    trades=('account','count')
).reset_index()

# Frequent vs Infrequent
trade_threshold = account_perf['trades'].median()
account_perf['freq_segment'] = np.where(
    account_perf['trades'] > trade_threshold,
    "Frequent",
    "Infrequent"
)

# -----------------------------
# 5. CLUSTERING (Bonus)
# -----------------------------

cluster_features = account_perf[['total_pnl','win_rate','avg_leverage']]
kmeans = KMeans(n_clusters=3, random_state=42)
account_perf['cluster'] = kmeans.fit_predict(cluster_features)

# -----------------------------
# 6. SIMPLE PREDICTIVE MODEL (Bonus)
# -----------------------------

daily = merged.groupby('date').agg(
    total_pnl=('closedPnL','sum'),
    avg_leverage=('leverage','mean'),
    trades=('account','count')
).reset_index()

daily['profit_bucket'] = np.where(daily['total_pnl'] > 0, 1, 0)

X = daily[['avg_leverage','trades']]
y = daily['profit_bucket']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nModel Performance\n")
print(classification_report(y_test, pred))

# -----------------------------
# 7. PLOTS
# -----------------------------

sns.boxplot(x='Classification', y='closedPnL', data=merged)
plt.title("PnL Distribution by Sentiment")
plt.savefig("pnl_by_sentiment.png")
plt.show()

sns.scatterplot(data=account_perf,
                x='total_pnl',
                y='win_rate',
                hue='cluster')
plt.title("Trader Clusters")
plt.savefig("trader_clusters.png")
plt.show()