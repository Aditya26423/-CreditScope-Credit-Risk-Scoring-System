"""
train_model.py
----------------
Trains and compares XGBoost and LightGBM classifiers for loan-default prediction.
Saves the best model + evaluation report + ROC curve plot.
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    roc_curve, classification_report, confusion_matrix
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RANDOM_STATE = 42


def load_data(path="data/processed_loans.csv"):
    df = pd.read_csv(path)
    y = df["default"]
    X = df.drop(columns=["default"])
    return X, y


def evaluate(model, X_test, y_test, name):
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        "model": name,
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
    }
    print(f"\n--- {name} ---")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, preds))
    return metrics, proba


def plot_roc_curves(results, y_test, save_path="models/roc_comparison.png"):
    plt.figure(figsize=(6, 5))
    for name, proba in results.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved ROC comparison plot -> {save_path}")


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=RANDOM_STATE,
    )
    lgbm = LGBMClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    xgb.fit(X_train, y_train)
    lgbm.fit(X_train, y_train)

    all_metrics = []
    roc_data = {}

    for name, model in [("XGBoost", xgb), ("LightGBM", lgbm)]:
        metrics, proba = evaluate(model, X_test, y_test, name)
        all_metrics.append(metrics)
        roc_data[name] = proba

    plot_roc_curves(roc_data, y_test)

    # Pick best model by ROC-AUC
    best = max(all_metrics, key=lambda m: m["roc_auc"])
    best_model = xgb if best["model"] == "XGBoost" else lgbm

    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(list(X_train.columns), "models/feature_names.pkl")

    with open("models/metrics.json", "w") as f:
        json.dump({"all_models": all_metrics, "best_model": best["model"]}, f, indent=2)

    print(f"\n✅ Best model: {best['model']} (ROC-AUC={best['roc_auc']}) saved -> models/best_model.pkl")


if __name__ == "__main__":
    main()
