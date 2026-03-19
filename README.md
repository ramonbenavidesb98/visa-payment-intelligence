# Visa Payment Intelligence — Product Analyst Case Study

An end-to-end product analytics project analyzing a global payment network — modeled after Visa's transaction data across Credit, Debit, Prepaid, Installments, and Flex products. Built to demonstrate how a product analyst thinks about payment network performance, market expansion, fraud risk, and product KPIs.

> *Built as part of my preparation for a Product Analyst role in the payments industry. I wanted to go beyond surface-level familiarity with payment networks and develop a genuine analytical view of how transaction data drives product decisions at global scale.*

---

## Business Questions Answered

| Question | Method |
|---|---|
| Which payment products drive the most volume — and which carry the most risk? | Product portfolio analysis |
| Which markets are growing fastest and where should we expand next? | Geographic & market expansion analysis |
| How are digital channels (mobile, contactless) growing vs. physical? | Channel adoption & tokenization analysis |
| What merchant categories are driving the most growth? | Merchant category trend analysis |
| When and where does fraud most commonly occur? | Fraud pattern analysis + ML model |
| What does the executive KPI view look like? | Multi-metric product dashboard |

---

## Key Findings & Product Insights

**Product Portfolio:**
- Credit dominates volume at ~45% share but carries a higher fraud rate (1.8%) than Debit (0.9%)
- Prepaid shows the highest fraud rate (2.5%) — signals a need for enhanced verification controls
- Installments has the highest average transaction size ($420) — strong candidate for targeted growth

**Market Expansion:**
- Brazil and India show the highest growth rates year-over-year — emerging market opportunity
- Cross-border transactions represent 18.4% of volume — a significant revenue driver for the network
- US remains the largest market but growth is slower than emerging markets

**Digital Adoption:**
- Mobile App and Contactless channels are growing faster than In-store
- Tokenization rate stands at 28.1% — significant headroom for expansion given security and UX benefits
- Online channel carries the highest fraud rate — a key product risk to address

**Fraud Intelligence:**
- Fraud peaks between midnight and 4am — time-based risk scoring is a high-value intervention
- High-value transactions (>$500) carry disproportionate fraud risk
- Online channel fraud rate is 1.5x the network average — checkout security is a product priority
- AI fraud model achieves AUC 0.602 on synthetic data — real-world performance significantly higher with richer feature sets

**Product Recommendations:**
1. Accelerate tokenization adoption — target mobile and contactless channels first, as they already have high receptivity
2. Invest in emerging market infrastructure for Brazil and India — both show strong growth signals
3. Implement time-aware fraud scoring — late-night transactions warrant higher scrutiny thresholds
4. Develop Prepaid-specific risk controls — highest fraud rate in the portfolio suggests a product gap
5. Grow Installments — highest avg transaction value with moderate fraud rate makes it the best risk/reward expansion bet

---

## Visualizations

### Transaction Volume & Network Performance
![Volume Trend](01_volume_trend.png)

### Product Portfolio — Credit, Debit, Prepaid, Installments & Flex
![Product Portfolio](02_product_portfolio.png)

### Global Market Expansion Analysis
![Market Expansion](03_market_expansion.png)

### Channel Performance & Digital Adoption
![Channel Analysis](04_channel_analysis.png)

### Merchant Category Trends
![Merchant Trends](05_merchant_trends.png)

### AI-Powered Fraud Detection Model
![Fraud Model](06_fraud_model.png)

### Executive KPI Dashboard
![KPI Dashboard](07_kpi_dashboard.png)

---

## Dataset

50,000 synthetic transactions generated to mirror real-world payment network patterns:
- **9 global markets** — US, UK, Germany, Brazil, India, Japan, Australia, Mexico, Canada
- **5 payment products** — Credit, Debit, Prepaid, Installments, Flex
- **5 channels** — In-store, Online, Mobile App, Contactless, ATM
- **8 merchant categories** — Retail, Food & Dining, Travel, E-commerce, Healthcare, Grocery, Entertainment, Utilities
- **2-year period** — Jan 2023 to Dec 2024 with seasonality and growth trends baked in

Data generation logic incorporates: seasonality (holiday peaks, summer travel), market-specific GDP adjustments, fraud patterns by time/channel/amount, tokenization adoption curves, and cross-border transaction modeling.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data Generation | Python (Pandas, NumPy) — realistic synthetic payments data |
| SQL Metrics | Standard SQL — approval rates, fraud rates, volume by segment |
| Analysis | Python — Pandas, Matplotlib, Seaborn |
| Fraud Model | scikit-learn — Gradient Boosting Classifier |
| Visualizations | Matplotlib, Seaborn |

---

## Project Structure

```
visa-payment-intelligence/
├── data/
│   ├── generate_data.py      # Synthetic transaction generator
│   └── transactions.csv      # 50,000 transaction records
├── analysis/
│   └── payment_intelligence.py  # Full analysis + fraud model
├── outputs/
│   ├── 01_volume_trend.png
│   ├── 02_product_portfolio.png
│   ├── 03_market_expansion.png
│   ├── 04_channel_analysis.png
│   ├── 05_merchant_trends.png
│   ├── 06_fraud_model.png
│   └── 07_kpi_dashboard.png
└── README.md
```

---

## How to Run

```bash
# Generate data
python data/generate_data.py

# Run full analysis
python analysis/payment_intelligence.py
```

**Requirements:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

---

## About

Built by **Ramon Benavides** — analytics and operations professional with nearly 3 years of experience building forecasting models, data pipelines, and decision-support systems.

- [Portfolio](https://ramonbenavidesb98.github.io)
- [LinkedIn](https://linkedin.com/in/ramonbenavides)
- [GitHub](https://github.com/ramonbenavidesb98)
