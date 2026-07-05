"""
feature_engineering.py
------------------------
Builds financial-ratio features used for credit risk scoring.
This is the module you'll want to expand and cite on your resume /
walk through in interviews — it shows domain-aware feature design,
not just raw columns fed into a model.
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Core financial ratios ---
    df["debt_to_income"] = df["existing_debt"] / df["annual_income"].replace(0, np.nan)
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"].replace(0, np.nan)
    df["income_per_year_employed"] = df["annual_income"] / (df["employment_years"] + 1)
    df["debt_per_open_account"] = df["existing_debt"] / (df["num_open_accounts"] + 1)

    # --- Credit behavior signals ---
    df["delinquency_rate"] = df["num_delinquencies_2y"] / (df["credit_history_years"] + 1)
    df["credit_score_band"] = pd.cut(
        df["credit_score"],
        bins=[0, 580, 670, 740, 800, 850],
        labels=["poor", "fair", "good", "very_good", "excellent"],
    )

    # --- Affordability signal ---
    df["estimated_monthly_payment"] = df["loan_amount"] / 36  # assume 3yr term
    df["payment_to_income_monthly"] = df["estimated_monthly_payment"] / (df["annual_income"] / 12)

    # --- Stability signal ---
    df["stability_score"] = (
        df["employment_years"].clip(upper=15) / 15 * 0.5
        + df["credit_history_years"].clip(upper=20) / 20 * 0.5
    )

    # --- Clean up infinities from any zero-income edge cases ---
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(df.median(numeric_only=True))

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns for model input."""
    df = df.copy()
    cat_cols = ["home_ownership", "loan_purpose", "credit_score_band"]
    df = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns], drop_first=True)
    return df


if __name__ == "__main__":
    raw = pd.read_csv("data/raw_loans.csv")
    feats = engineer_features(raw)
    feats = encode_categoricals(feats)
    feats.to_csv("data/processed_loans.csv", index=False)
    print(f"Engineered features saved -> data/processed_loans.csv ({feats.shape[1]} columns)")
