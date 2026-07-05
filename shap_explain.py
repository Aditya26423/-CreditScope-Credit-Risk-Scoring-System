"""
shap_explain.py
------------------
Generates global and local SHAP explanations for the trained credit-risk model.
Outputs:
  - models/shap_summary.png        (global feature importance)
  - models/shap_values.pkl         (cached SHAP values for the dashboard)
"""

import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt


def main():
    model = joblib.load("models/best_model.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    df = pd.read_csv("data/processed_loans.csv")
    X = df[feature_names]

    # Sample for speed on large datasets
    X_sample = X.sample(n=min(2000, len(X)), random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Global importance plot
    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig("models/shap_summary.png", dpi=150, bbox_inches="tight")
    print("Saved global SHAP summary -> models/shap_summary.png")

    # Cache explainer + a sample for reuse in the Streamlit dashboard
    joblib.dump(explainer, "models/shap_explainer.pkl")
    print("Saved SHAP explainer -> models/shap_explainer.pkl")


if __name__ == "__main__":
    main()
