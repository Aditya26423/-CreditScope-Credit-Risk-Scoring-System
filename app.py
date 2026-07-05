"""
app.py — CreditScope Dashboard
--------------------------------
Streamlit app for risk officers to score a loan applicant and see a
SHAP-based explanation of the decision, plus a portfolio-level risk view.

Run with:  streamlit run dashboard/app.py
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import shap
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.feature_engineering import engineer_features, encode_categoricals

st.set_page_config(page_title="CreditScope — Risk Dashboard", layout="wide")

MODEL_PATH = "models/best_model.pkl"
FEATURES_PATH = "models/feature_names.pkl"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    explainer = shap.TreeExplainer(model)
    return model, feature_names, explainer


st.title("💳 CreditScope — Credit Risk Scoring Dashboard")
st.caption("Loan default prediction with transparent, explainable risk scoring for underwriters.")

try:
    model, feature_names, explainer = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model artifacts not found. Run the pipeline first:\n\n"
        "```\npython data/generate_data.py\npython src/feature_engineering.py\n"
        "python src/train_model.py\npython src/shap_explain.py\n```"
    )
    st.stop()

tab1, tab2 = st.tabs(["🔍 Score an Applicant", "📊 Portfolio Overview"])

# ---------------- TAB 1: Single applicant scoring ----------------
with tab1:
    st.subheader("Applicant Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 80, 35)
        annual_income = st.number_input("Annual Income (₹)", 100000, 10000000, 800000, step=10000)
        loan_amount = st.number_input("Loan Amount (₹)", 10000, 5000000, 300000, step=10000)
        employment_years = st.number_input("Employment (years)", 0.0, 40.0, 4.0)

    with col2:
        credit_history_years = st.number_input("Credit History (years)", 0.0, 45.0, 6.0)
        num_open_accounts = st.number_input("Open Accounts", 0, 30, 5)
        num_delinquencies_2y = st.number_input("Delinquencies (2y)", 0, 10, 0)
        credit_score = st.slider("Credit Score", 300, 850, 700)

    with col3:
        existing_debt = st.number_input("Existing Debt (₹)", 0, 5000000, 150000, step=10000)
        home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN"])
        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["debt_consolidation", "home_improvement", "credit_card",
             "small_business", "medical", "major_purchase"],
        )
        verified_income = st.selectbox("Income Verified?", ["Yes", "No"]) == "Yes"

    if st.button("Score Applicant", type="primary"):
        raw = pd.DataFrame([{
            "age": age, "annual_income": annual_income, "loan_amount": loan_amount,
            "employment_years": employment_years, "credit_history_years": credit_history_years,
            "num_open_accounts": num_open_accounts, "num_delinquencies_2y": num_delinquencies_2y,
            "credit_score": credit_score, "existing_debt": existing_debt,
            "home_ownership": home_ownership, "loan_purpose": loan_purpose,
            "verified_income": int(verified_income),
            "credit_utilization": 0.3,  # placeholder — could be a form input too
        }])

        feats = engineer_features(raw)
        feats = encode_categoricals(feats)
        feats = feats.reindex(columns=feature_names, fill_value=0)

        proba = model.predict_proba(feats)[0, 1]
        risk_label = "🔴 High Risk" if proba >= 0.5 else ("🟡 Medium Risk" if proba >= 0.25 else "🟢 Low Risk")

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Default Probability", f"{proba:.1%}")
            st.markdown(f"### {risk_label}")

        with c2:
            st.markdown("**Why this decision? (SHAP explanation)**")
            shap_values = explainer.shap_values(feats)
            fig, ax = plt.subplots(figsize=(7, 4))
            shap.plots._waterfall.waterfall_legacy(
                explainer.expected_value, shap_values[0], feature_names=feature_names, show=False
            )
            st.pyplot(fig, bbox_inches="tight")

# ---------------- TAB 2: Portfolio overview ----------------
with tab2:
    st.subheader("Portfolio Risk Overview")
    try:
        df = pd.read_csv("data/processed_loans.csv")
        X = df[feature_names]
        proba_all = model.predict_proba(X)[:, 1]
        df["predicted_risk"] = proba_all

        col1, col2, col3 = st.columns(3)
        col1.metric("Applicants Scored", f"{len(df):,}")
        col2.metric("Avg Predicted Default Risk", f"{proba_all.mean():.1%}")
        col3.metric("High-Risk Applicants (>50%)", f"{(proba_all >= 0.5).sum():,}")

        st.markdown("**Risk Distribution**")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(proba_all, bins=40, color="#4C72B0")
        ax.set_xlabel("Predicted Default Probability")
        ax.set_ylabel("Number of Applicants")
        st.pyplot(fig)

        st.markdown("**Global Feature Importance**")
        st.image("models/shap_summary.png", use_column_width=True)

    except FileNotFoundError:
        st.warning("Run the training pipeline first to populate portfolio data.")
