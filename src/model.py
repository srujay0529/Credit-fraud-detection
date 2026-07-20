"""
model.py
Defines the Random Forest fraud-detection model. Class imbalance is
handled via class_weight='balanced' (no synthetic data required).
An optional SMOTE-based resampling helper is also provided for
experimentation/comparison.
"""

from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE


def build_model(n_estimators=200, max_depth=12, random_state=42):
    """
    Returns a RandomForestClassifier configured to handle class
    imbalance internally via balanced class weights.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return model


def apply_smote(X_train, y_train, random_state=42):
    """
    Alternative imbalance-handling strategy: oversample the minority
    (fraud) class with SMOTE before training.

    Use EITHER class_weight='balanced' OR SMOTE, not both, to avoid
    over-correcting for the imbalance.
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


if __name__ == "__main__":
    model = build_model()
    print(model)
