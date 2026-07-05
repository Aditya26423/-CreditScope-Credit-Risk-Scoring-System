# 💳 CreditScope – AI-Powered Credit Risk Scoring System

> An end-to-end machine learning application for predicting loan default risk using Gradient Boosting models (XGBoost & LightGBM) with SHAP explainability and an interactive Streamlit dashboard for financial institutions.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-brightgreen)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-orange)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## 📌 Overview

Financial institutions must accurately estimate the probability that a borrower will default on a loan. Traditional scoring systems often behave as black boxes, making it difficult for risk officers to understand why an applicant was approved or rejected.

**CreditScope** addresses this challenge by combining powerful gradient-boosting models with **SHAP Explainable AI**, enabling transparent and interpretable credit risk predictions.

The project also includes an interactive **Streamlit dashboard** where underwriters can evaluate applicants individually and monitor portfolio-level risk.

---

# 🚀 Features

### 📊 Advanced Feature Engineering

Generate meaningful financial indicators including:

- Debt-to-Income Ratio (DTI)
- Loan-to-Income Ratio
- Credit Utilization
- Delinquency Rate
- Payment-to-Income Ratio
- Financial Stability Score

---

### 🤖 Machine Learning Models

Compare multiple boosting algorithms:

- XGBoost
- LightGBM

Evaluation Metrics:

- ROC-AUC
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

### ⚖️ Class Imbalance Handling

Supports:

- `scale_pos_weight`
- `class_weight="balanced"`

Improves prediction performance for default cases.

---

### 🔍 Explainable AI (SHAP)

Provides both:

- Global Feature Importance
- Individual Applicant Waterfall Explanation

Risk officers can understand exactly **why** a prediction was made.

---

### 📈 Interactive Streamlit Dashboard

Dashboard includes:

✅ Real-time applicant scoring

✅ Risk probability prediction

✅ SHAP explanations

✅ Portfolio risk distribution

✅ Feature importance visualization

---

# 📂 Project Structure

```
CreditScope/
│
├── data/
│   ├── generate_data.py
│   └── raw_loans.csv              # Optional real dataset
│
├── src/
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── shap_explain.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   ├── trained_model.pkl
│   ├── metrics.json
│   ├── shap_summary.png
│   └── plots/
│
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/CreditScope.git

cd CreditScope
```

Create virtual environment

**Windows**

```bash
python -m venv venv

venv\Scripts\activate
```

**Linux / Mac**

```bash
python3 -m venv venv

source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Project

### Step 1 — Generate Dataset

```bash
python data/generate_data.py
```

---

### Step 2 — Feature Engineering

```bash
python src/feature_engineering.py
```

---

### Step 3 — Train Model

```bash
python src/train_model.py
```

---

### Step 4 — Generate SHAP Explanations

```bash
python src/shap_explain.py
```

---

### Step 5 — Launch Dashboard

```bash
streamlit run dashboard/app.py
```

---

# 📊 Sample Model Performance

| Model | ROC-AUC | Precision | Recall | F1 Score |
|---------|---------|-----------|---------|-----------|
| XGBoost | 0.744 | 0.394 | 0.561 | 0.463 |
| LightGBM | 0.750 | 0.378 | 0.580 | 0.457 |

> Results shown are obtained using the included synthetic dataset.

Real-world banking datasets generally achieve significantly better performance after proper feature engineering and hyperparameter tuning.

---

# 📈 Dashboard Preview

The Streamlit application provides:

- Applicant Risk Prediction
- Default Probability
- SHAP Waterfall Plot
- Portfolio Risk Distribution
- Feature Importance
- Prediction Confidence

---

# 📊 Explainability

Unlike traditional credit scoring systems, CreditScope provides transparent predictions using **SHAP (SHapley Additive Explanations).**

Users can:

- Understand global model behavior
- Analyze individual predictions
- Identify the most influential financial factors
- Improve trust in automated decisions

---

# 📁 Using Your Own Dataset

The repository includes a synthetic data generator for quick experimentation.

To use a real credit dataset:

1. Download any public credit dataset.
2. Place it inside

```
data/raw_loans.csv
```

3. Ensure there is a binary target column named:

```
default
```

4. Update column mappings inside:

```
src/feature_engineering.py
```

5. Retrain the model.

---

# 📚 Recommended Public Datasets

- LendingClub Loan Dataset
- HMEQ Home Equity Dataset
- German Credit Dataset (UCI)
- Home Credit Default Risk
