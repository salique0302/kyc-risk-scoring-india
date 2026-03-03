"""
KYC Risk Scoring System - India Market
======================================
Simulates KYC onboarding data for Indian customers and builds
a risk scoring model combining rule-based and ML approaches.

Author: Md Salique
Use Case: AML/KYC Analytics - American Express India Market
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import json, os, warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
N = 5000

# ── 1. Simulate KYC Customer Data ─────────────────────────────────────────────
def generate_kyc_data(n=N):
    states = ["Maharashtra","Karnataka","Delhi","Tamil Nadu","Gujarat","Rajasthan",
              "West Bengal","Uttar Pradesh","Telangana","Kerala"]
    customer_types = ["Individual","Sole Proprietor","Private Ltd","Partnership","HUF"]
    id_types       = ["PAN","Aadhaar","Passport","Voter ID","Driving License"]
    occupations    = ["Salaried","Self-Employed","Business Owner","Professional","Retired","Student"]

    data = {
        "customer_id"          : [f"AMEX-IND-{str(i).zfill(5)}" for i in range(1, n+1)],
        "customer_type"        : np.random.choice(customer_types, n, p=[0.55,0.20,0.12,0.08,0.05]),
        "state"                : np.random.choice(states, n),
        "occupation"           : np.random.choice(occupations, n),
        "age"                  : np.random.randint(21, 75, n),
        "annual_income_lakh"   : np.round(np.random.lognormal(3.2, 0.8, n), 2),
        "account_age_months"   : np.random.randint(1, 120, n),
        "primary_id_type"      : np.random.choice(id_types, n),
        "num_id_docs_submitted": np.random.randint(1, 5, n),
        "address_match_score"  : np.round(np.random.beta(7, 2, n), 3),  # 0-1
        "name_match_score"     : np.round(np.random.beta(8, 2, n), 3),
        "pep_flag"             : np.random.choice([0,1], n, p=[0.93,0.07]),   # Politically Exposed Person
        "adverse_media_flag"   : np.random.choice([0,1], n, p=[0.95,0.05]),
        "sanctions_hit"        : np.random.choice([0,1], n, p=[0.98,0.02]),
        "num_previous_reviews" : np.random.randint(0, 6, n),
        "transaction_velocity" : np.random.randint(1, 100, n),   # txns/month
        "avg_txn_amount_inr"   : np.round(np.random.lognormal(9, 1.2, n), 2),
        "cross_border_txn_pct" : np.round(np.random.beta(1.5, 8, n), 3),
        "cash_txn_pct"         : np.round(np.random.beta(2, 8, n), 3),
        "doc_expiry_days"      : np.random.randint(-30, 1825, n),  # negative = expired
        "review_tat_days"      : np.random.randint(1, 45, n),
        "escalation_flag"      : np.random.choice([0,1], n, p=[0.88,0.12]),
    }

    df = pd.DataFrame(data)

    # ── Rule-based risk score (0–100) ─────────────────────────────────────────
    df["rule_risk_score"] = 0
    df.loc[df["pep_flag"]           == 1, "rule_risk_score"] += 25
    df.loc[df["adverse_media_flag"] == 1, "rule_risk_score"] += 20
    df.loc[df["sanctions_hit"]      == 1, "rule_risk_score"] += 40
    df.loc[df["cross_border_txn_pct"] > 0.3, "rule_risk_score"] += 10
    df.loc[df["cash_txn_pct"]       > 0.4, "rule_risk_score"] += 8
    df.loc[df["doc_expiry_days"]    < 0,  "rule_risk_score"] += 15
    df.loc[df["address_match_score"] < 0.6, "rule_risk_score"] += 10
    df.loc[df["transaction_velocity"] > 80, "rule_risk_score"] += 7
    df.loc[df["escalation_flag"]    == 1, "rule_risk_score"] += 5
    df["rule_risk_score"] = df["rule_risk_score"].clip(0, 100)

    # ── Ground truth label (High Risk = 1) ────────────────────────────────────
    noise      = np.random.normal(0, 8, n)
    prob_high  = 1 / (1 + np.exp(-(df["rule_risk_score"] + noise - 35) / 12))
    df["is_high_risk"] = (prob_high > 0.5).astype(int)

    # ── Risk tier ─────────────────────────────────────────────────────────────
    def tier(s):
        if s < 25: return "Low"
        if s < 50: return "Medium"
        if s < 75: return "High"
        return "Critical"
    df["risk_tier"] = df["rule_risk_score"].apply(tier)

    return df

# ── 2. Feature Engineering ─────────────────────────────────────────────────────
def prepare_features(df):
    le = LabelEncoder()
    cat_cols = ["customer_type","state","occupation","primary_id_type","risk_tier"]
    df_enc = df.copy()
    for col in cat_cols:
        df_enc[col + "_enc"] = le.fit_transform(df_enc[col])

    feature_cols = [
        "age","annual_income_lakh","account_age_months","num_id_docs_submitted",
        "address_match_score","name_match_score","pep_flag","adverse_media_flag",
        "sanctions_hit","num_previous_reviews","transaction_velocity",
        "avg_txn_amount_inr","cross_border_txn_pct","cash_txn_pct",
        "doc_expiry_days","review_tat_days","escalation_flag","rule_risk_score",
        "customer_type_enc","state_enc","occupation_enc","primary_id_type_enc"
    ]
    return df_enc, feature_cols

# ── 3. Train Models ────────────────────────────────────────────────────────────
def train_models(df):
    df_enc, feature_cols = prepare_features(df)
    X = df_enc[feature_cols]
    y = df_enc["is_high_risk"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Random Forest"       : RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42),
        "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
    }

    results = {}
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
            y_prob = model.predict_proba(X_test_s)[:,1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:,1]

        auc = roc_auc_score(y_test, y_prob)
        cv  = cross_val_score(model, X_train if name != "Logistic Regression" else X_train_s,
                              y_train, cv=5, scoring="roc_auc").mean()
        report = classification_report(y_test, y_pred, output_dict=True)
        cm     = confusion_matrix(y_test, y_pred).tolist()

        results[name] = {
            "auc": round(auc, 4),
            "cv_auc": round(cv, 4),
            "precision_high_risk": round(report["1"]["precision"], 4),
            "recall_high_risk"   : round(report["1"]["recall"],    4),
            "f1_high_risk"       : round(report["1"]["f1-score"],  4),
            "confusion_matrix"   : cm
        }
        print(f"\n{'='*45}")
        print(f"  {name}")
        print(f"{'='*45}")
        print(f"  Test AUC          : {auc:.4f}")
        print(f"  CV AUC (5-fold)   : {cv:.4f}")
        print(f"  Precision (High)  : {report['1']['precision']:.4f}")
        print(f"  Recall    (High)  : {report['1']['recall']:.4f}")
        print(f"  F1        (High)  : {report['1']['f1-score']:.4f}")

    # Feature importances from best model
    rf = models["Random Forest"]
    fi = pd.DataFrame({"feature": feature_cols, "importance": rf.feature_importances_})
    fi = fi.sort_values("importance", ascending=False).head(10)

    return results, fi, df_enc

# ── 4. KPI Summary ────────────────────────────────────────────────────────────
def compute_kpis(df):
    kpis = {
        "total_customers"    : int(len(df)),
        "high_risk_count"    : int(df["is_high_risk"].sum()),
        "high_risk_rate_pct" : round(df["is_high_risk"].mean() * 100, 2),
        "pep_count"          : int(df["pep_flag"].sum()),
        "sanctions_count"    : int(df["sanctions_hit"].sum()),
        "adverse_media_count": int(df["adverse_media_flag"].sum()),
        "expired_docs_count" : int((df["doc_expiry_days"] < 0).sum()),
        "avg_review_tat"     : round(df["review_tat_days"].mean(), 1),
        "escalation_rate_pct": round(df["escalation_flag"].mean() * 100, 2),
        "tier_distribution"  : df["risk_tier"].value_counts().to_dict(),
        "risk_by_state"      : df.groupby("state")["is_high_risk"].mean().round(4).to_dict(),
        "risk_by_customer_type": df.groupby("customer_type")["is_high_risk"].mean().round(4).to_dict(),
        "risk_by_occupation" : df.groupby("occupation")["is_high_risk"].mean().round(4).to_dict(),
        "avg_risk_score_by_tier": df.groupby("risk_tier")["rule_risk_score"].mean().round(2).to_dict(),
        "monthly_reviews"    : int(len(df) / 12),  # simulated monthly load
    }
    return kpis

# ── 5. Run Pipeline ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🔍 KYC Risk Scoring System — India Market")
    print("=" * 50)

    print("\n[1/4] Generating synthetic KYC data...")
    df = generate_kyc_data(N)
    df.to_csv("kyc_customers.csv", index=False)
    print(f"      ✓ {N} customer records generated → kyc_customers.csv")

    print("\n[2/4] Training risk models...")
    model_results, feature_importance, df_enc = train_models(df)

    print("\n[3/4] Computing KPIs...")
    kpis = compute_kpis(df)
    print(f"      ✓ High-risk rate : {kpis['high_risk_rate_pct']}%")
    print(f"      ✓ PEP customers  : {kpis['pep_count']}")
    print(f"      ✓ Sanctions hits : {kpis['sanctions_count']}")
    print(f"      ✓ Avg Review TAT : {kpis['avg_review_tat']} days")

    print("\n[4/4] Saving data for dashboard...")
    output = {
        "kpis"              : kpis,
        "model_results"     : model_results,
        "feature_importance": feature_importance.to_dict(orient="records"),
        "risk_distribution" : df["rule_risk_score"].describe().round(2).to_dict(),
        "sample_high_risk"  : df[df["is_high_risk"]==1][
            ["customer_id","customer_type","state","occupation",
             "rule_risk_score","risk_tier","pep_flag","adverse_media_flag","sanctions_hit"]
        ].head(20).to_dict(orient="records"),
        "score_histogram"   : {
            "bins"  : list(range(0, 105, 5)),
            "counts": [int(x) for x in pd.cut(df["rule_risk_score"],
                        bins=range(0, 105, 5), right=False).value_counts().sort_index().values]
        }
    }
    with open("kyc_dashboard_data.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n✅ Pipeline complete!")
    print("   → kyc_customers.csv")
    print("   → kyc_dashboard_data.json")
    print("\n   Next: Open kyc_dashboard.html in your browser\n")
