"""
data_loader.py
Loads the credit card transactions dataset, scales Time/Amount,
and produces a stratified train/test split.
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "../data/creditcard.csv"
SCALERS_PATH = "../models/scalers.pkl"


def load_data(path=DATA_PATH, test_size=0.2, random_state=42, scalers_path=SCALERS_PATH):
    """
    Args:
        path (str): path to creditcard.csv
        test_size (float): fraction of data held out for testing
        random_state (int): reproducibility seed
        scalers_path (str): where to save the fitted Amount/Time scalers, so
            inference code (app.py) can reuse the exact same scaling instead
            of re-fitting a new scaler on whatever batch gets uploaded later
            (re-fitting per-upload silently breaks single-row predictions,
            since a StandardScaler fit on one value always maps it to 0.0).

    Returns:
        X_train, X_test, y_train, y_test (pandas DataFrames/Series)
    """
    df = pd.read_csv(path)

    # V1-V28 are already PCA-transformed and scaled.
    # Time and Amount are the only raw features, so we scale them too.
    amount_scaler = StandardScaler()
    time_scaler = StandardScaler()
    df["scaled_amount"] = amount_scaler.fit_transform(df[["Amount"]])
    df["scaled_time"] = time_scaler.fit_transform(df[["Time"]])
    df = df.drop(["Amount", "Time"], axis=1)

    if scalers_path:
        os.makedirs(os.path.dirname(scalers_path), exist_ok=True)
        joblib.dump({"amount_scaler": amount_scaler, "time_scaler": time_scaler}, scalers_path)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("\nTrain class distribution:")
    print(y_train.value_counts())
    print("\nTest class distribution:")
    print(y_test.value_counts())
