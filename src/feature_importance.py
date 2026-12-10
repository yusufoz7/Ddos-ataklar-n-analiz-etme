import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_feature_importance(model, feature_names: list, top_n: int = 15, title: str = "Feature Importance"):
    """
    Plot top N most important features from a tree-based model.

    Parameters
    ----------
    model        : fitted tree-based model (e.g. RandomForestClassifier)
    feature_names: list of feature names after preprocessing
    top_n        : number of top features to display
    title        : plot title
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not have feature_importances_. Use a tree-based model.")

    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(10, 6))
    plt.barh(range(top_n), importances[top_idx], color="steelblue")
    plt.yticks(range(top_n), [feature_names[i] for i in top_idx])
    plt.xlabel("Importance Score")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def get_top_features(model, feature_names: list, top_n: int = 15) -> pd.DataFrame:
    """
    Return a DataFrame of the top N most important features and their scores.

    Parameters
    ----------
    model        : fitted tree-based model
    feature_names: list of feature names after preprocessing
    top_n        : number of top features to return

    Returns
    -------
    pd.DataFrame with columns ['feature', 'importance'] sorted descending
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model does not have feature_importances_. Use a tree-based model.")

    importances = model.feature_importances_
    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    return df