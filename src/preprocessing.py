import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SkewnessLogTransformer(BaseEstimator, TransformerMixin):
    """
    Automatically detects skewed features and applies log1p transformation.
    Also detects and drops constant features (zero variance / NaN skewness).

    Parameters
    ----------
    skewness_threshold : float
        Features with skewness above this value will be log-transformed. Default 1.0.
    """

    def __init__(self, skewness_threshold: float = 1.0):
        self.skewness_threshold = skewness_threshold
        self.skewed_features_ = []
        self.const_features_ = []

    def fit(self, X, y=None):
        skewness = X.select_dtypes(include=[np.number]).apply(
            lambda x: skew(x.dropna())
        )

        self.skewed_features_ = skewness[
            skewness > self.skewness_threshold
        ].index.tolist()

        self.const_features_ = skewness[
            pd.isna(skewness)
        ].index.tolist()

        print(f"Features to log transform: {len(self.skewed_features_)}")
        print(f"Constant features to drop: {len(self.const_features_)}")

        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()

        for feature in self.skewed_features_:
            if feature in X_transformed.columns:
                X_transformed[feature] = np.log1p(X_transformed[feature])

        for feature in self.const_features_:
            if feature in X_transformed.columns:
                X_transformed.drop(feature, axis=1, inplace=True)

        return X_transformed


def build_pipeline() -> Pipeline:
    """
    Build and return the full preprocessing pipeline:
      1. SkewnessLogTransformer — log-transforms skewed features, drops constants
      2. SimpleImputer          — median imputation for remaining NaNs
      3. StandardScaler         — standardize features
    """
    pipeline = Pipeline([
        ("treat_skewness", SkewnessLogTransformer(skewness_threshold=1.0)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return pipeline


def get_feature_names(pipeline: Pipeline, X_train: pd.DataFrame) -> list:
    """
    Return feature names after preprocessing (excludes dropped constant features).
    """
    const_features = pipeline.named_steps["treat_skewness"].const_features_
    return [col for col in X_train.columns if col not in const_features]