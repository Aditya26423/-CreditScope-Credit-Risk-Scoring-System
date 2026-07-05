"""
generate_data.py
------------------
Generates a realistic synthetic loan-applicant dataset for CreditScope.

Why synthetic data?
- Real credit datasets (LendingClub, German Credit, HMEQ) are the natural fit for this
  project, but they require manual download from Kaggle/UCI (login-gated).
- This script produces a statistically realistic stand-in with the same feature
  families (income, debt, credit history, employment) so the pipeline runs end-to-end
  immediately.
- SWAP-IN INSTRUCTIONS: To use a real dataset instead, download e.g. the HMEQ dataset
  (https://www.kaggle.com/datasets/ajay1735/hmeq-data) or LendingClub loan data, place
  the CSV in data/raw_loans.csv, and skip running this script. Keep the target column
  named `default` (1 = defaulted, 0 = repaid).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 15000  # number of synthetic applicants


def generate_loan_dataset(n=N):
    age = np.random.randint(21, 65, n)
    annual_income = np.random.lognormal(mean=10.8, sigma=0.5, size=n).round(0)
    loan_amount = np.random.lognormal(mean=9.5, sigma=0.6, size=n).round(0)
    employment_years = np.clip(np.random.exponential(scale=5, size=n), 0, 40).round(1)
    credit_history_years = np.clip(np.random.exponential(scale=8, size=n), 0, 45).round(1)
    num_open_accounts = np.random.poisson(lam=5, size=n)
    num_delinquencies_2y = np.random.poisson(lam=0.3, size=n)
    credit_score = np.clip(np.random.normal(680, 75, n), 300, 850).round(0)
    existing_debt = np.clip(np.random.lognormal(mean=8.5, sigma=0.8, size=n), 0, None).round(0)
    home_ownership = np.random.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.4, 0.45, 0.15])
    loan_purpose = np.random.choice(
        ["debt_consolidation", "home_improvement", "credit_card",
         "small_business", "medical", "major_purchase"],
        n, p=[0.35, 0.15, 0.2, 0.1, 0.1, 0.1]
    )
    verified_income = np.random.choice([1, 0], n, p=[0.6, 0.4])

    # ---- Engineered financial ratios (kept here so raw drivers exist for feature_engineering.py too)
    dti = existing_debt / annual_income  # debt-to-income
    loan_to_income = loan_amount / annual_income
    credit_utilization = np.clip(np.random.beta(2, 5, n), 0, 1)

    # ---- Latent default probability (logistic function of realistic risk drivers)
    z = (
        1.0
        + 3.0 * dti
        + 2.0 * loan_to_income
        + 1.8 * credit_utilization
        - 0.006 * credit_score
        + 0.35 * num_delinquencies_2y
        - 0.04 * employment_years
        - 0.02 * credit_history_years
        - 0.5 * verified_income
        + np.random.normal(0, 0.6, n)  # noise
    )
    prob_default = 1 / (1 + np.exp(-z))
    default = np.random.binomial(1, prob_default)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "employment_years": employment_years,
        "credit_history_years": credit_history_years,
        "num_open_accounts": num_open_accounts,
        "num_delinquencies_2y": num_delinquencies_2y,
        "credit_score": credit_score,
        "existing_debt": existing_debt,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        "verified_income": verified_income,
        "credit_utilization": credit_utilization,
        "default": default,
    })
    return df


if __name__ == "__main__":
    df = generate_loan_dataset()
    df.to_csv("data/raw_loans.csv", index=False)
    print(f"Generated {len(df)} rows -> data/raw_loans.csv")
    print(f"Default rate: {df['default'].mean():.2%}")
