"""
train.py
Trains the Random Forest fraud detector and saves it to disk.

Usage (from the src/ directory):
    python train.py
"""

import os
import joblib

from data_loader import load_data
from model import build_model

MODELS_DIR = "../models"


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()

    model = build_model()
    print("Training Random Forest on", X_train.shape[0], "transactions...")
    model.fit(X_train, y_train)

    model_path = os.path.join(MODELS_DIR, "fraud_model.pkl")
    joblib.dump(model, model_path)
    print("Model trained and saved to:", model_path)

    return model, X_test, y_test


if __name__ == "__main__":
    main()
