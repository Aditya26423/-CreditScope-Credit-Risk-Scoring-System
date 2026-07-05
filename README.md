# CreditScope: Credit Risk Scoring System

Predicts loan default risk using gradient-boosted trees (XGBoost / LightGBM), with
SHAP-based explainability so underwriters can see *why* a decision was made — not
just the score. Includes an interactive Streamlit dashboard for risk officers.

## Features
- **Feature engineering** on financial ratios: debt-to-income, loan-to-income,
  credit utilization, delinquency rate, payment-to-income, stability score
- **Model comparison**: XGBoost vs LightGBM, evaluated on ROC-AUC, precision, recall, F1
- **Class imbalance handling** via `scale_pos_weight` / `class_weight="balanced"`
- **Explainability**: global SHAP summary plots + per-applicant waterfall explanations
- **Streamlit dashboard**: score individual applicants in real time, view portfolio-level
  risk distribution and feature importance

## Project Structure
```
CreditScope/
├── data/
│   └── generate_data.py       # synthetic loan dataset (swap for real data — see below)
├── src/
│   ├── feature_engineering.py # financial ratio + categorical encoding
│   ├── train_model.py         # XGBoost/LightGBM training + evaluation
│   └── shap_explain.py        # global SHAP explainability
├── dashboard/
│   └── app.py                 # Streamlit risk-officer dashboard
├── models/                    # saved model, metrics, plots (generated)
├── requirements.txt
└── README.md
```

## Quickstart
```bash
# 1. Clone and set up environment
git clone https://github.com/<your-username>/CreditScope.git
cd CreditScope
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate data → engineer features → train → explain
python data/generate_data.py
python src/feature_engineering.py
python src/train_model.py
python src/shap_explain.py

# 3. Launch the dashboard
streamlit run dashboard/app.py
```

## Using a Real Dataset
This repo ships with a synthetic data generator so the pipeline runs immediately.
For a portfolio-ready version, swap in a real dataset:
- [HMEQ Home Equity dataset](https://www.kaggle.com/datasets/ajay1735/hmeq-data)
- [LendingClub Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- [German Credit Data (UCI)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)

Just place the CSV at `data/raw_loans.csv` with a binary `default` target column, then
run `feature_engineering.py` onward — the column names in `feature_engineering.py` will
need to match your source columns.

## Results (on synthetic data)
Run `train_model.py` to regenerate — typical output:

| Model     | ROC-AUC | Precision | Recall | F1   |
|-----------|---------|-----------|--------|------|
| XGBoost   | 0.744   | 0.394     | 0.561  | 0.463|
| LightGBM  | 0.750   | 0.378     | 0.580  | 0.457|

*(Measured on the synthetic dataset shipped with this repo — real credit data typically
pushes ROC-AUC higher, e.g. 0.80–0.90, once real historical signal is present. Re-run
`train_model.py` after swapping in a real dataset and update this table.)*

## Resume Bullet Points (customize the metrics after your own run)
- Engineered financial-ratio features (DTI, loan-to-income, credit utilization) and
  trained XGBoost/LightGBM classifiers to predict loan default, achieving ~0.75 ROC-AUC
  on a held-out test set (higher on real-world credit data).
- Applied SHAP for model explainability, surfacing top default drivers (debt-to-income,
  credit score, delinquency history) for underwriter-facing transparency.
- Built an interactive Streamlit dashboard enabling risk officers to score applicants
  in real time with per-decision SHAP waterfall explanations.
- Addressed class imbalance in the target variable using weighted loss functions,
  improving recall on the minority (default) class.

## Tech Stack
Python · XGBoost · LightGBM · SHAP · Scikit-learn · Pandas · NumPy · Streamlit · Matplotlib

## License
MIT
