"""
Visa Payment Intelligence — Synthetic Dataset Generator
Generates realistic payment transaction data modeled after
global card network transaction patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

N_TRANSACTIONS = 50000
START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 12, 31)

PAYMENT_TYPES = {
    "Credit":  {"share": 0.45, "avg_amount": 142, "std": 180, "fraud_rate": 0.018},
    "Debit":   {"share": 0.35, "avg_amount": 67,  "std": 85,  "fraud_rate": 0.009},
    "Prepaid": {"share": 0.12, "avg_amount": 38,  "std": 45,  "fraud_rate": 0.025},
    "Installments": {"share": 0.05, "avg_amount": 420, "std": 320, "fraud_rate": 0.012},
    "Flex":    {"share": 0.03, "avg_amount": 285, "std": 210, "fraud_rate": 0.015},
}

MERCHANT_CATEGORIES = {
    "Retail":          {"share": 0.22, "avg_amount": 85,  "growth": 0.08},
    "Food & Dining":   {"share": 0.18, "avg_amount": 42,  "growth": 0.12},
    "Travel":          {"share": 0.14, "avg_amount": 380, "growth": 0.15},
    "Entertainment":   {"share": 0.10, "avg_amount": 65,  "growth": 0.20},
    "Healthcare":      {"share": 0.09, "avg_amount": 210, "growth": 0.06},
    "Grocery":         {"share": 0.12, "avg_amount": 78,  "growth": 0.04},
    "E-commerce":      {"share": 0.10, "avg_amount": 95,  "growth": 0.25},
    "Utilities":       {"share": 0.05, "avg_amount": 145, "growth": 0.02},
}

MARKETS = {
    "United States":  {"share": 0.38, "currency": "USD", "gdp_index": 1.0},
    "United Kingdom": {"share": 0.12, "currency": "GBP", "gdp_index": 0.85},
    "Germany":        {"share": 0.09, "currency": "EUR", "gdp_index": 0.82},
    "Brazil":         {"share": 0.08, "currency": "BRL", "gdp_index": 0.45},
    "India":          {"share": 0.10, "currency": "INR", "gdp_index": 0.30},
    "Japan":          {"share": 0.07, "currency": "JPY", "gdp_index": 0.78},
    "Australia":      {"share": 0.06, "currency": "AUD", "gdp_index": 0.80},
    "Mexico":         {"share": 0.05, "currency": "MXN", "gdp_index": 0.35},
    "Canada":         {"share": 0.05, "currency": "CAD", "gdp_index": 0.88},
}

CHANNELS = ["In-store", "Online", "Mobile App", "Contactless", "ATM"]
CHANNEL_WEIGHTS = [0.30, 0.28, 0.22, 0.15, 0.05]

ISSUERS = ["Chase", "Bank of America", "Wells Fargo", "Citibank", "Capital One",
           "HSBC", "Barclays", "Deutsche Bank", "SBI", "Santander"]

def random_date(start, end):
    delta = end - start
    return start + timedelta(
        days=random.randint(0, delta.days),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59)
    )

def apply_seasonality(date, base_amount):
    month = date.month
    # Holiday season boost
    if month in [11, 12]: return base_amount * 1.35
    # Summer travel boost
    if month in [6, 7, 8]: return base_amount * 1.15
    # Post-holiday dip
    if month in [1, 2]: return base_amount * 0.85
    return base_amount

def apply_growth_trend(date, base_amount, growth_rate):
    months_from_start = (date.year - 2023) * 12 + date.month
    monthly_growth = (1 + growth_rate) ** (months_from_start / 12)
    return base_amount * monthly_growth

transactions = []
payment_types = list(PAYMENT_TYPES.keys())
payment_weights = [PAYMENT_TYPES[p]["share"] for p in payment_types]
merchant_cats = list(MERCHANT_CATEGORIES.keys())
merchant_weights = [MERCHANT_CATEGORIES[m]["share"] for m in merchant_cats]
markets = list(MARKETS.keys())
market_weights = [MARKETS[m]["share"] for m in markets]

for i in range(N_TRANSACTIONS):
    txn_date = random_date(START_DATE, END_DATE)
    payment_type = np.random.choice(payment_types, p=payment_weights)
    merchant_cat = np.random.choice(merchant_cats, p=merchant_weights)
    market = np.random.choice(markets, p=market_weights)
    channel = np.random.choice(CHANNELS, p=CHANNEL_WEIGHTS)
    issuer = random.choice(ISSUERS)

    pt = PAYMENT_TYPES[payment_type]
    mc = MERCHANT_CATEGORIES[merchant_cat]

    base_amount = max(1, np.random.lognormal(
        np.log(mc["avg_amount"]), 0.8
    ))
    base_amount = apply_seasonality(txn_date, base_amount)
    base_amount = apply_growth_trend(txn_date, base_amount, mc["growth"])
    amount = round(base_amount * MARKETS[market]["gdp_index"], 2)

    # Fraud logic — higher on weekends, late night, high amount
    fraud_base = pt["fraud_rate"]
    hour = txn_date.hour
    if hour < 4 or hour > 22: fraud_base *= 2.0
    if txn_date.weekday() >= 5: fraud_base *= 1.3
    if amount > 500: fraud_base *= 1.8
    if channel == "Online": fraud_base *= 1.5
    is_fraud = random.random() < min(fraud_base, 0.15)

    # Approval logic
    if is_fraud and random.random() < 0.35:
        status = "Declined"
    elif amount > 2000 and random.random() < 0.08:
        status = "Declined"
    else:
        status = "Approved"

    # Response time (ms) — faster for contactless, slower for international
    base_response = 180
    if channel == "Contactless": base_response = 95
    if channel == "ATM": base_response = 250
    if market != "United States": base_response += random.randint(20, 80)
    response_time_ms = max(50, int(np.random.normal(base_response, 40)))

    transactions.append({
        "transaction_id": f"TXN{i+1:06d}",
        "date": txn_date.strftime("%Y-%m-%d"),
        "month": txn_date.strftime("%Y-%m"),
        "hour": hour,
        "day_of_week": txn_date.strftime("%A"),
        "payment_type": payment_type,
        "merchant_category": merchant_cat,
        "market": market,
        "currency": MARKETS[market]["currency"],
        "channel": channel,
        "issuer": issuer,
        "amount_usd": amount,
        "status": status,
        "is_fraud": int(is_fraud),
        "response_time_ms": response_time_ms,
        "is_cross_border": int(market != "United States" and random.random() < 0.3),
        "is_tokenized": int(channel in ["Mobile App", "Contactless"] and random.random() < 0.75),
    })

df = pd.DataFrame(transactions)
df.to_csv("/home/claude/visa_project/data/transactions.csv", index=False)

print(f"Generated {len(df):,} transactions")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Total volume: ${df[df['status']=='Approved']['amount_usd'].sum():,.0f}")
print(f"Approval rate: {(df['status']=='Approved').mean():.1%}")
print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
print(f"Cross-border rate: {df['is_cross_border'].mean():.1%}")
print(f"Tokenization rate: {df['is_tokenized'].mean():.1%}")
