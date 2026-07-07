import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# ---- LOAD ----
trades = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

# ---- DATE CONVERSION ----
# Trades: 'Timestamp' is epoch milliseconds
trades['datetime'] = pd.to_datetime(trades['Timestamp'], unit='ms', errors='coerce')
trades['date'] = trades['datetime'].dt.date

# Sentiment: 'date' column is already a clean string
sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date

# ---- SANITY CHECK DATE OVERLAP — DO NOT SKIP THIS ----
print("Trades date range:", trades['date'].min(), "to", trades['date'].max())
print("Sentiment date range:", sentiment['date'].min(), "to", sentiment['date'].max())

# ---- MERGE ----
df = trades.merge(sentiment, on='date', how='left')
print("\nRows before merge:", len(trades), "| Rows after merge:", len(df))
print("Rows with no sentiment match:", df['classification'].isna().sum())

df = df.dropna(subset=['classification'])
print("Rows remaining after dropping unmatched:", len(df))

# ---- CHECK CATEGORICAL VALUES BEFORE ENCODING ----
print("\nClassification values:", df['classification'].unique())
print("Side values:", df['Side'].unique())
print("Direction values:", df['Direction'].unique())

# ---- ENCODE SENTIMENT ----
sentiment_map = {
    'Extreme Fear': 0, 'Fear': 1, 'Neutral': 2, 'Greed': 3, 'Extreme Greed': 4
}
df['sentiment_score'] = df['classification'].map(sentiment_map)

# ---- CORE METRICS ----
df['is_win'] = df['Closed PnL'] > 0

win_rate = df.groupby('classification')['is_win'].mean() * 100
pnl_stats = df.groupby('classification')['Closed PnL'].agg(['mean', 'median', 'sum', 'count'])

# Use Direction if it has Long/Short-style values, else fall back to Side
long_ratio = df.groupby('classification')['Direction'].apply(
    lambda x: x.astype(str).str.contains('Long', case=False, na=False).mean() * 100
)

avg_size_leverage = df.groupby('classification')[['Size USD']].mean()

print("\n=== WIN RATE % ===\n", win_rate)
print("\n=== PNL STATS ===\n", pnl_stats)
print("\n=== LONG % (by Direction) ===\n", long_ratio)
print("\n=== AVG TRADE SIZE USD ===\n", avg_size_leverage)

# ---- STATISTICAL TESTS ----
corr, p_val = stats.pearsonr(df['sentiment_score'], df['Closed PnL'])
print(f"\nPearson correlation (sentiment vs PnL): r={corr:.4f}, p={p_val:.4f}")

spearman_corr, spearman_p = stats.spearmanr(df['sentiment_score'], df['Closed PnL'])
print(f"Spearman correlation: r={spearman_corr:.4f}, p={spearman_p:.4f}")

groups = [df[df['classification'] == cat]['Closed PnL'].dropna() for cat in df['classification'].unique()]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"ANOVA: F={f_stat:.4f}, p={p_anova:.4f}")

# ---- CHARTS ----
order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
order = [o for o in order if o in df['classification'].unique()]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.barplot(x=order, y=win_rate.reindex(order).values, ax=axes[0,0])
axes[0,0].set_title('Win Rate % by Sentiment')
axes[0,0].tick_params(axis='x', rotation=30)

sns.barplot(x=order, y=pnl_stats.reindex(order)['mean'], ax=axes[0,1])
axes[0,1].set_title('Average PnL by Sentiment')
axes[0,1].tick_params(axis='x', rotation=30)

sns.boxplot(x='classification', y='Closed PnL', data=df, order=order, ax=axes[1,0], showfliers=False)
axes[1,0].set_title('PnL Distribution by Sentiment')
axes[1,0].tick_params(axis='x', rotation=30)

sns.barplot(x=order, y=long_ratio.reindex(order).values, ax=axes[1,1])
axes[1,1].set_title('Long Trade % by Sentiment')
axes[1,1].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig('sentiment_analysis.png', dpi=150)
plt.show()