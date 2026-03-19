"""
Visa Payment Intelligence — Product Analyst Case Study
Full analysis: transaction trends, KPIs, fraud detection,
market expansion, and product recommendations.
Author: Ramon Benavides
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs('/home/claude/visa_project/outputs', exist_ok=True)

# ── Style ────────────────────────────────────────────────────
NAVY   = "#0B1C2C"
TEAL   = "#00A589"
GOLD   = "#F5A623"
RED    = "#E24B4A"
MID    = "#5A6A7A"
LIGHT  = "#D0D8DF"
BLUE   = "#378ADD"

TYPE_COLORS = {
    "Credit": NAVY, "Debit": TEAL, "Prepaid": GOLD,
    "Installments": BLUE, "Flex": "#8A9AAA"
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': MID, 'xtick.color': MID, 'ytick.color': MID,
    'axes.titleweight': 'bold', 'axes.titlecolor': NAVY,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.color': LIGHT,
})

# ── Load ─────────────────────────────────────────────────────
df = pd.read_csv('/home/claude/visa_project/data/transactions.csv')
df['date_dt'] = pd.to_datetime(df['date'])
approved = df[df['status'] == 'Approved'].copy()

print(f"Dataset: {len(df):,} transactions | {df['market'].nunique()} markets | {df['payment_type'].nunique()} payment types")
print(f"Approved volume: ${approved['amount_usd'].sum():,.0f}")
print(f"Overall fraud rate: {df['is_fraud'].mean():.2%}")
print(f"Approval rate: {(df['status']=='Approved').mean():.1%}\n")


# ════════════════════════════════════════════════════════════════
# 1. TRANSACTION VOLUME & REVENUE TREND
# ════════════════════════════════════════════════════════════════
monthly = approved.groupby('month').agg(
    volume=('amount_usd', 'sum'),
    count=('transaction_id', 'count'),
    avg_txn=('amount_usd', 'mean')
).reset_index()
monthly['month_dt'] = pd.to_datetime(monthly['month'])
monthly = monthly.sort_values('month_dt')
monthly['volume_m'] = monthly['volume'] / 1_000_000

fig, axes = plt.subplots(2, 1, figsize=(13, 8))

axes[0].fill_between(monthly['month_dt'], monthly['volume_m'], alpha=0.15, color=TEAL)
axes[0].plot(monthly['month_dt'], monthly['volume_m'], color=TEAL, lw=2.5)
axes[0].set_title("Monthly Payment Volume (USD)", pad=12)
axes[0].set_ylabel("Volume ($M)")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))

axes[1].bar(monthly['month_dt'], monthly['count'] / 1000,
            color=[TEAL if i % 2 == 0 else NAVY for i in range(len(monthly))],
            width=20, alpha=0.85)
axes[1].set_title("Monthly Transaction Count", pad=12)
axes[1].set_ylabel("Transactions (K)")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}K"))

plt.suptitle("Payment Network Performance — Jan 2023 to Dec 2024",
             fontsize=14, fontweight='bold', color=NAVY, y=1.01)
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/01_volume_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Volume trend saved")


# ════════════════════════════════════════════════════════════════
# 2. PAYMENT TYPE ANALYSIS — PRODUCT PORTFOLIO VIEW
# ════════════════════════════════════════════════════════════════
type_stats = approved.groupby('payment_type').agg(
    volume=('amount_usd', 'sum'),
    count=('transaction_id', 'count'),
    avg_amount=('amount_usd', 'mean'),
).reset_index()
type_stats['volume_share'] = type_stats['volume'] / type_stats['volume'].sum()
type_stats['fraud_rate'] = df.groupby('payment_type')['is_fraud'].mean().reindex(type_stats['payment_type']).values
type_stats = type_stats.sort_values('volume', ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Volume share donut
colors = [TYPE_COLORS.get(p, MID) for p in type_stats['payment_type']]
wedges, texts, autotexts = axes[0].pie(
    type_stats['volume_share'], labels=type_stats['payment_type'],
    autopct='%1.1f%%', colors=colors, startangle=90,
    pctdistance=0.82, wedgeprops=dict(width=0.55)
)
for t in autotexts: t.set_fontsize(8)
axes[0].set_title("Volume Share by Product Type")

# Avg transaction size
bars = axes[1].bar(type_stats['payment_type'], type_stats['avg_amount'],
                    color=colors, width=0.55)
axes[1].set_title("Average Transaction Amount")
axes[1].set_ylabel("Avg Amount (USD)")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
for bar, val in zip(bars, type_stats['avg_amount']):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f"${val:,.0f}", ha='center', fontsize=8, color=NAVY, fontweight='bold')

# Fraud rate by product
fraud_colors = [RED if v > 0.02 else TEAL for v in type_stats['fraud_rate']]
bars2 = axes[2].bar(type_stats['payment_type'], type_stats['fraud_rate'] * 100,
                     color=fraud_colors, width=0.55)
axes[2].set_title("Fraud Rate by Product")
axes[2].set_ylabel("Fraud Rate (%)")
axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
axes[2].axhline(y=type_stats['fraud_rate'].mean() * 100, color=NAVY, ls='--', lw=1.2, alpha=0.6)
axes[2].text(4.5, type_stats['fraud_rate'].mean() * 100 + 0.05,
             'avg', fontsize=8, color=NAVY)

plt.suptitle("Product Portfolio Analysis — Credit, Debit, Prepaid, Installments & Flex",
             fontsize=13, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/02_product_portfolio.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Product portfolio saved")


# ════════════════════════════════════════════════════════════════
# 3. MARKET & GEOGRAPHIC EXPANSION ANALYSIS
# ════════════════════════════════════════════════════════════════
market_stats = approved.groupby('market').agg(
    volume=('amount_usd', 'sum'),
    count=('transaction_id', 'count'),
    avg_amount=('amount_usd', 'mean'),
).reset_index().sort_values('volume', ascending=True)

# Growth: compare H2 2024 vs H1 2023
approved_copy = approved.copy()
approved_copy['period'] = approved_copy['month'].apply(
    lambda m: 'H1_2023' if m <= '2023-06' else ('H2_2024' if m >= '2024-07' else 'mid')
)
growth = approved_copy[approved_copy['period'].isin(['H1_2023','H2_2024'])].groupby(
    ['market','period'])['amount_usd'].sum().unstack().fillna(0)
if 'H1_2023' in growth.columns and 'H2_2024' in growth.columns:
    growth['growth_pct'] = (growth['H2_2024'] - growth['H1_2023']) / growth['H1_2023'] * 100
else:
    growth['growth_pct'] = 0
market_stats = market_stats.merge(growth[['growth_pct']], on='market', how='left')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors_market = [TEAL if i >= len(market_stats) - 3 else '#94A3B8'
                 for i in range(len(market_stats))]
axes[0].barh(market_stats['market'], market_stats['volume'] / 1e6,
             color=colors_market, height=0.6)
axes[0].set_title("Payment Volume by Market")
axes[0].set_xlabel("Volume ($M)")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))

growth_sorted = market_stats.sort_values('growth_pct', ascending=True)
colors_growth = [TEAL if v > 0 else RED for v in growth_sorted['growth_pct']]
axes[1].barh(growth_sorted['market'], growth_sorted['growth_pct'],
             color=colors_growth, height=0.6)
axes[1].set_title("Volume Growth Rate (H1 2023 → H2 2024)")
axes[1].set_xlabel("Growth (%)")
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
axes[1].axvline(x=0, color=NAVY, lw=0.8, alpha=0.5)

plt.suptitle("Global Market Expansion Analysis", fontsize=13, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/03_market_expansion.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Market expansion saved")


# ════════════════════════════════════════════════════════════════
# 4. CHANNEL & DIGITAL ADOPTION
# ════════════════════════════════════════════════════════════════
channel_stats = approved.groupby('channel').agg(
    volume=('amount_usd', 'sum'),
    count=('transaction_id', 'count'),
    avg_amount=('amount_usd', 'mean'),
    tokenization_rate=('is_tokenized', 'mean'),
    response_ms=('response_time_ms', 'mean'),
).reset_index().sort_values('count', ascending=False)

fraud_by_channel = df.groupby('channel')['is_fraud'].mean()
channel_stats['fraud_rate'] = channel_stats['channel'].map(fraud_by_channel)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ch_colors = [TEAL, NAVY, GOLD, BLUE, MID]

axes[0,0].bar(channel_stats['channel'], channel_stats['count'] / 1000,
              color=ch_colors[:len(channel_stats)], width=0.55)
axes[0,0].set_title("Transaction Count by Channel")
axes[0,0].set_ylabel("Transactions (K)")

axes[0,1].bar(channel_stats['channel'], channel_stats['tokenization_rate'] * 100,
              color=ch_colors[:len(channel_stats)], width=0.55)
axes[0,1].set_title("Tokenization Rate by Channel")
axes[0,1].set_ylabel("Tokenization Rate (%)")
axes[0,1].axhline(y=channel_stats['tokenization_rate'].mean() * 100,
                   color=RED, ls='--', lw=1.2, alpha=0.7)

axes[1,0].bar(channel_stats['channel'], channel_stats['response_ms'],
              color=ch_colors[:len(channel_stats)], width=0.55)
axes[1,0].set_title("Avg Response Time by Channel (ms)")
axes[1,0].set_ylabel("Response Time (ms)")

axes[1,1].bar(channel_stats['channel'], channel_stats['fraud_rate'] * 100,
              color=[RED if v > channel_stats['fraud_rate'].mean() else TEAL
                     for v in channel_stats['fraud_rate']], width=0.55)
axes[1,1].set_title("Fraud Rate by Channel")
axes[1,1].set_ylabel("Fraud Rate (%)")

plt.suptitle("Channel Performance & Digital Adoption",
             fontsize=13, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/04_channel_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Channel analysis saved")


# ════════════════════════════════════════════════════════════════
# 5. MERCHANT CATEGORY TRENDS
# ════════════════════════════════════════════════════════════════
cat_monthly = approved.groupby(['month', 'merchant_category'])['amount_usd'].sum().reset_index()
cat_monthly['month_dt'] = pd.to_datetime(cat_monthly['month'])
top_cats = approved.groupby('merchant_category')['amount_usd'].sum().nlargest(5).index

fig, ax = plt.subplots(figsize=(13, 6))
cat_colors = [TEAL, NAVY, GOLD, BLUE, RED]
for i, cat in enumerate(top_cats):
    data = cat_monthly[cat_monthly['merchant_category'] == cat].sort_values('month_dt')
    ax.plot(data['month_dt'], data['amount_usd'] / 1000, label=cat,
            color=cat_colors[i], lw=2, marker='o', markersize=3)

ax.set_title("Monthly Volume by Merchant Category (Top 5)", pad=12)
ax.set_ylabel("Volume ($K)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))
ax.legend(frameon=False, loc='upper left')
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/05_merchant_trends.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Merchant trends saved")


# ════════════════════════════════════════════════════════════════
# 6. FRAUD DETECTION MODEL
# ════════════════════════════════════════════════════════════════
print("\n── Fraud Detection Model ──")

model_df = df.copy()
le = LabelEncoder()
for col in ['payment_type', 'merchant_category', 'market', 'channel', 'day_of_week']:
    model_df[col + '_enc'] = le.fit_transform(model_df[col])

features = ['amount_usd', 'hour', 'response_time_ms', 'is_cross_border', 'is_tokenized',
            'payment_type_enc', 'merchant_category_enc', 'market_enc', 'channel_enc', 'day_of_week_enc']

X = model_df[features]
y = model_df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      random_state=42, stratify=y)
model = GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                    learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)
auc = roc_auc_score(y_test, y_prob)
print(f"Fraud Detection AUC: {auc:.3f}")

from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(y_test, y_prob)

importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True).tail(8)
feat_labels = [f.replace('_enc','').replace('_',' ').title() for f in importances.index]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].plot(fpr, tpr, color=TEAL, lw=2.5, label=f'AUC = {auc:.3f}')
axes[0].plot([0,1],[0,1], '--', color=LIGHT, lw=1)
axes[0].fill_between(fpr, tpr, alpha=0.1, color=TEAL)
axes[0].set_title("ROC Curve — Fraud Detection Model")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(frameon=False)

axes[1].barh(feat_labels, importances.values,
             color=[TEAL if v == importances.max() else '#94A3B8' for v in importances.values],
             height=0.55)
axes[1].set_title("Feature Importance")
axes[1].set_xlabel("Importance Score")

fraud_probs = y_prob[y_test == 1]
legit_probs = y_prob[y_test == 0]
axes[2].hist(legit_probs, bins=40, alpha=0.6, color=TEAL, label='Legitimate', density=True)
axes[2].hist(fraud_probs, bins=40, alpha=0.6, color=RED, label='Fraudulent', density=True)
axes[2].set_title("Fraud Probability Distribution")
axes[2].set_xlabel("Fraud Probability Score")
axes[2].legend(frameon=False)

plt.suptitle(f"AI-Powered Fraud Detection — Gradient Boosting (AUC: {auc:.3f})",
             fontsize=13, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/06_fraud_model.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Fraud model saved")


# ════════════════════════════════════════════════════════════════
# 7. KPI EXECUTIVE DASHBOARD
# ════════════════════════════════════════════════════════════════
cross_border = approved[approved['is_cross_border'] == 1]
tokenized = approved[approved['is_tokenized'] == 1]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

# Approval rate trend
monthly_approval = df.groupby('month').apply(
    lambda x: (x['status'] == 'Approved').mean() * 100
).reset_index()
monthly_approval.columns = ['month', 'approval_rate']
monthly_approval['month_dt'] = pd.to_datetime(monthly_approval['month'])
axes[0,0].plot(monthly_approval['month_dt'], monthly_approval['approval_rate'],
               color=TEAL, lw=2.5)
axes[0,0].fill_between(monthly_approval['month_dt'], monthly_approval['approval_rate'],
                        99, alpha=0.1, color=TEAL)
axes[0,0].set_title("Approval Rate Trend (%)")
axes[0,0].set_ylim(98, 100)
axes[0,0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))

# Cross-border volume by market
cb_market = cross_border.groupby('market')['amount_usd'].sum().sort_values(ascending=False).head(6)
axes[0,1].bar(range(len(cb_market)), cb_market.values / 1000,
              color=[TEAL if i == 0 else '#94A3B8' for i in range(len(cb_market))], width=0.6)
axes[0,1].set_xticks(range(len(cb_market)))
axes[0,1].set_xticklabels([m[:8] for m in cb_market.index], rotation=30, ha='right', fontsize=8)
axes[0,1].set_title("Cross-Border Volume by Market ($K)")
axes[0,1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))

# Tokenization growth
tok_monthly = approved.groupby('month')['is_tokenized'].mean() * 100
tok_monthly.index = pd.to_datetime(tok_monthly.index)
axes[0,2].fill_between(tok_monthly.index, tok_monthly.values, alpha=0.2, color=NAVY)
axes[0,2].plot(tok_monthly.index, tok_monthly.values, color=NAVY, lw=2.5)
axes[0,2].set_title("Tokenization Adoption Rate (%)")
axes[0,2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))

# Fraud by time of day
fraud_by_hour = df.groupby('hour')['is_fraud'].mean() * 100
axes[1,0].bar(fraud_by_hour.index, fraud_by_hour.values,
              color=[RED if v > fraud_by_hour.mean() else TEAL for v in fraud_by_hour.values],
              width=0.7)
axes[1,0].set_title("Fraud Rate by Hour of Day")
axes[1,0].set_xlabel("Hour")
axes[1,0].set_ylabel("Fraud Rate (%)")
axes[1,0].axhline(y=fraud_by_hour.mean(), color=NAVY, ls='--', lw=1, alpha=0.7)

# Response time trend
resp_monthly = approved.groupby('month')['response_time_ms'].mean()
resp_monthly.index = pd.to_datetime(resp_monthly.index)
axes[1,1].plot(resp_monthly.index, resp_monthly.values, color=GOLD, lw=2.5)
axes[1,1].fill_between(resp_monthly.index, resp_monthly.values, alpha=0.15, color=GOLD)
axes[1,1].set_title("Avg Transaction Response Time (ms)")
axes[1,1].set_ylabel("Response Time (ms)")

# E-commerce vs in-store growth
digital = approved[approved['channel'].isin(['Online', 'Mobile App'])]
physical = approved[approved['channel'].isin(['In-store', 'Contactless'])]
dig_monthly = digital.groupby('month')['amount_usd'].sum() / 1000
phys_monthly = physical.groupby('month')['amount_usd'].sum() / 1000
dig_monthly.index = pd.to_datetime(dig_monthly.index)
phys_monthly.index = pd.to_datetime(phys_monthly.index)
axes[1,2].plot(dig_monthly.index, dig_monthly.values, color=TEAL, lw=2.5, label='Digital')
axes[1,2].plot(phys_monthly.index, phys_monthly.values, color=NAVY, lw=2.5, label='Physical')
axes[1,2].set_title("Digital vs Physical Channel Volume ($K)")
axes[1,2].legend(frameon=False)
axes[1,2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))

plt.suptitle("Product KPI Dashboard — Executive View",
             fontsize=14, fontweight='bold', color=NAVY)
plt.tight_layout()
plt.savefig('/home/claude/visa_project/outputs/07_kpi_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ KPI dashboard saved")


# ════════════════════════════════════════════════════════════════
# EXECUTIVE SUMMARY
# ════════════════════════════════════════════════════════════════
total_vol = approved['amount_usd'].sum()
approval_rate = (df['status'] == 'Approved').mean()
fraud_rate = df['is_fraud'].mean()
cross_border_rate = approved['is_cross_border'].mean()
tokenization_rate = approved['is_tokenized'].mean()
top_market = approved.groupby('market')['amount_usd'].sum().idxmax()
fastest_growing = market_stats.sort_values('growth_pct', ascending=False).iloc[0]['market']

print("\n── Executive Summary ──")
print(f"Total Approved Volume: ${total_vol:,.0f}")
print(f"Network Approval Rate: {approval_rate:.1%}")
print(f"Fraud Rate:            {fraud_rate:.2%}")
print(f"Cross-Border Rate:     {cross_border_rate:.1%}")
print(f"Tokenization Rate:     {tokenization_rate:.1%}")
print(f"Top Market:            {top_market}")
print(f"Fastest Growing:       {fastest_growing}")
print(f"Fraud Model AUC:       {auc:.3f}")
print("\n✓ All outputs saved to /home/claude/visa_project/outputs/")
