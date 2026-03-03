# 🛡 KYC Risk Scoring System — India Market

> **AML/Compliance Analytics | American Express-style Portfolio Project**  
> Python · scikit-learn · Pandas · Interactive HTML Dashboard

---

## 📌 Overview

This project builds an end-to-end **KYC (Know Your Customer) Risk Scoring System** designed for the India market. It combines **rule-based risk logic** with **supervised ML models** to identify high-risk customers requiring Enhanced Due Diligence (EDD).

The system mirrors real-world AML/KYC workflows at financial institutions — scoring customers based on PEP status, sanctions screening, transaction behavior, document validity, and identity match scores.

---

## 🎯 Business Problem

Financial institutions must assess KYC risk for every customer to comply with:
- **PMLA (Prevention of Money Laundering Act)** — India
- **RBI KYC Master Direction 2016** (updated 2023)
- **FATF Recommendations** on Customer Due Diligence

Manually reviewing thousands of customers is infeasible. This system automates risk tiering to **prioritize high-risk cases** and **reduce false positives**.

---

## 🏗️ Architecture

```
Raw Customer Data
       ↓
Rule-Based Scoring Engine     ← PEP, Sanctions, Adverse Media, Doc Expiry...
       ↓
Feature Engineering           ← Encode categories, normalize signals
       ↓
ML Models (RF / GBM / LR)    ← Supervised classification (AUC ~0.97)
       ↓
Risk Tier Assignment          ← Low / Medium / High / Critical
       ↓
Executive Dashboard           ← KPIs, distributions, state-wise heatmap
```

---

## 📊 Model Results

| Model               | Test AUC | CV AUC | Precision | Recall | F1    |
|---------------------|----------|--------|-----------|--------|-------|
| Random Forest       | 0.9717   | 0.9711 | 0.7273    | 0.5926 | 0.6531|
| Gradient Boosting   | 0.9733   | 0.9659 | 0.6889    | 0.5741 | 0.6263|
| Logistic Regression | 0.9740   | 0.9778 | 0.7045    | 0.5741 | 0.6327|

**Best Model: Logistic Regression** (highest AUC & CV AUC — good generalizability)

---

## 🔑 Key Features Used

| Feature                | Importance | Category       |
|------------------------|-----------|----------------|
| Composite Rule Score   | 36.7%     | Derived         |
| Sanctions Match        | 14.4%     | Screening       |
| PEP Flag               | 9.6%      | Screening       |
| Cross-border Txn %     | 4.0%      | Behavior        |
| Document Expiry Days   | 3.6%      | Compliance      |
| Adverse Media Flag     | 3.4%      | Screening       |

---

## 📈 KPI Summary (5,000 customers)

- **High-Risk Rate:** 5.42% (271 customers)
- **PEP Customers:** 372
- **Sanctions Hits:** 87
- **Avg Review TAT:** 22.5 days
- **Escalation Rate:** 11.96%

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install pandas scikit-learn numpy

# 2. Run the model pipeline
python kyc_risk_model.py

# 3. Open the dashboard
open kyc_dashboard.html  # or double-click the file
```

**Outputs:**
- `kyc_customers.csv` — 5,000 synthetic customer records
- `kyc_dashboard_data.json` — Processed KPIs and metrics
- `kyc_dashboard.html` — Interactive analytics dashboard

---

## 🗂 Project Structure

```
project1-kyc-risk-scoring/
├── kyc_risk_model.py       # Data generation + ML pipeline
├── kyc_dashboard.html      # Interactive dashboard (standalone HTML)
├── kyc_customers.csv       # Generated dataset
├── kyc_dashboard_data.json # Dashboard data
└── README.md
```

---

## 💡 Key Concepts Demonstrated

- **CDD vs EDD** — Customer Due Diligence vs Enhanced Due Diligence
- **PEP Screening** — Politically Exposed Person identification
- **Sanctions Screening** — OFAC/UN/India list matching simulation
- **Risk Tiering** — Low / Medium / High / Critical segmentation
- **AML Typologies** — Cross-border exposure, cash transaction patterns
- **Process Metrics** — TAT, escalation rate, false positive rate

---

## 📚 Compliance Context

This project is aligned with:
- **PMLA 2002** — India's primary AML legislation
- **RBI Master Direction on KYC** — Regulatory framework
- **FATF CDD Recommendations** — International AML standards
- **Project Fusion** — AmEx's global KYC transformation initiative

---

*Built by Md Salique · AI & Finance Analytics Portfolio*
