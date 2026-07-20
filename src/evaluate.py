"""
evaluate.py
Evaluates the trained fraud detector on the held-out test set.
Accuracy alone is misleading on this dataset (fraud is ~0.17% of
transactions), so precision, recall, F1, ROC-AUC and AUC-PR
(average precision) are reported instead.

Usage (from the src/ directory):
    python evaluate.py
"""

import joblib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from data_loader import load_data

MODEL_PATH = "../models/fraud_model.pkl"


def main():
    _, X_test, _, y_test = load_data()

    model = joblib.load(MODEL_PATH)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nROC-AUC:", round(roc_auc_score(y_test, y_proba), 4))
    print("AUC-PR (Average Precision):", round(average_precision_score(y_test, y_proba), 4))


if __name__ == "__main__":
    main()
