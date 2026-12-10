import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(X_train, y_train, **kwargs) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.

    Parameters
    ----------
    X_train : array-like, preprocessed training features
    y_train : array-like, training labels
    **kwargs : additional arguments passed to LogisticRegression

    Returns
    -------
    Fitted LogisticRegression model
    """
    params = {"max_iter": 1000, "random_state": 42}
    params.update(kwargs)

    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    print("Logistic Regression training complete.")
    return model


def train_random_forest(X_train, y_train, **kwargs) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.

    Parameters
    ----------
    X_train : array-like, preprocessed training features
    y_train : array-like, training labels
    **kwargs : additional arguments passed to RandomForestClassifier

    Returns
    -------
    Fitted RandomForestClassifier model
    """
    params = {"n_estimators": 100, "random_state": 42, "n_jobs": -1}
    params.update(kwargs)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    print("Random Forest training complete.")
    return model


def save_model(model, path: str):
    """Save a trained model to disk using joblib."""
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path: str):
    """Load a model from disk."""
    model = joblib.load(path)
    print(f"Model loaded from {path}")
    return model