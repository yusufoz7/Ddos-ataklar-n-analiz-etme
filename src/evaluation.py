import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import learning_curve


def evaluate_model(model, X_test, y_test, model_name: str = "Model", digits: int = 4):
    """
    Print classification report for a trained model.

    Parameters
    ----------
    model      : fitted sklearn classifier
    X_test     : preprocessed test features
    y_test     : true test labels
    model_name : name shown in the report header
    digits     : decimal places in the report
    """
    y_pred = model.predict(X_test)
    print(f"\n=== {model_name} — Classification Report ===")
    print(classification_report(y_test, y_pred, digits=digits))
    return y_pred


def plot_confusion_matrix(y_test, y_pred, labels=None, title: str = "Confusion Matrix"):
    """
    Plot a labelled confusion matrix heatmap.

    Parameters
    ----------
    y_test  : true labels
    y_pred  : predicted labels
    labels  : list of class names (auto-detected if None)
    title   : plot title
    """
    if labels is None:
        labels = sorted(set(y_test))

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.show()

    # Print raw numbers for reporting
    tn, fp, fn, tp = cm.ravel()
    print(f"True Negatives  (BENIGN correct):        {tn}")
    print(f"False Positives (BENIGN → DDoS):         {fp}")
    print(f"False Negatives (DDoS missed):           {fn}")
    print(f"True Positives  (DDoS correct):          {tp}")


def plot_learning_curve(model, X_train, y_train, model_name: str = "Model", cv: int = 5):
    """
    Plot learning curves to diagnose overfitting/underfitting.

    Parameters
    ----------
    model      : fitted sklearn classifier
    X_train    : preprocessed training features
    y_train    : training labels
    model_name : name shown in the plot title
    cv         : number of cross-validation folds
    """
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X_train,
        y_train,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, label="Training Score", marker="o")
    plt.plot(train_sizes, val_mean, label="Validation Score", marker="o")
    plt.fill_between(train_sizes, train_scores.min(axis=1), train_scores.max(axis=1), alpha=0.1)
    plt.fill_between(train_sizes, val_scores.min(axis=1), val_scores.max(axis=1), alpha=0.1)
    plt.xlabel("Training Size")
    plt.ylabel("F1 Score")
    plt.title(f"Learning Curve — {model_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def compare_models(models: dict, X_test, y_test):
    """
    Print a comparison table of accuracy and F1 score for multiple models.

    Parameters
    ----------
    models : dict of {model_name: fitted_model}
    X_test : preprocessed test features
    y_test : true test labels
    """
    print(f"\n{'Model':<25} {'Accuracy':<12} {'F1 Macro':<12}")
    print("-" * 50)
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        print(f"{name:<25} {acc:<12.4f} {f1:<12.4f}")