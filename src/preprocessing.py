import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SkewnessLogTransformer(BaseEstimator, TransformerMixin):
    """
    Çarpık (skewed) dağılıma sahip özellikleri otomatik tespit edip log1p dönüşümü uygular.
    Ayrıca sabit (varyansı sıfır / NaN çarpıklığa sahip) özellikleri tespit edip çıkarır.

    Parametreler
    ------------
    skewness_threshold : float
        Çarpıklık değeri bu eşiğin üzerinde olan özelliklere log dönüşümü uygulanır. Varsayılan: 1.0.
    """

    def __init__(self, skewness_threshold: float = 1.0):
        self.skewness_threshold = skewness_threshold
        self.skewed_features_ = []
        self.const_features_ = []

    def fit(self, X, y=None):
        X_temiz = X.copy()
        numeric_cols = X_temiz.select_dtypes(include=[np.number]).columns
        X_temiz[numeric_cols] = X_temiz[numeric_cols].mask(X_temiz[numeric_cols] < 0)

        skewness = X_temiz[numeric_cols].apply(lambda x: skew(x.dropna()))

        self.skewed_features_ = skewness[
            skewness > self.skewness_threshold
        ].index.tolist()

        self.const_features_ = skewness[pd.isna(skewness)].index.tolist()

        print(f"Log dönüşümü uygulanacak özellik sayısı: {len(self.skewed_features_)}")
        print(f"Çıkarılacak sabit özellik sayısı: {len(self.const_features_)}")

        return self

    def transform(self, X, y=None):
        X_transformed = X.copy()

        # Canlı tahmin (inference) sırasında gelebilecek sonsuz ve negatif değerlere karşı koruma
        X_transformed.replace([np.inf, -np.inf], np.nan, inplace=True)
        numeric_cols = X_transformed.select_dtypes(include=[np.number]).columns
        X_transformed[numeric_cols] = X_transformed[numeric_cols].mask(
            X_transformed[numeric_cols] < 0
        )

        for feature in self.skewed_features_:
            if feature in X_transformed.columns:
                X_transformed[feature] = np.log1p(X_transformed[feature])

        for feature in self.const_features_:
            if feature in X_transformed.columns:
                X_transformed.drop(feature, axis=1, inplace=True)

        return X_transformed


def build_pipeline() -> Pipeline:
    """
    Tam ön işleme hattını (pipeline) oluşturur ve döndürür:
    1. SkewnessLogTransformer — Çarpık özelliklere log dönüşümü uygular, sabit sütunları atar
    2. SimpleImputer          — Kalan eksik değerleri medyan ile doldurur
    3. StandardScaler         — Özellikleri standartlaştırır
    """
    pipeline = Pipeline([
        ("treat_skewness", SkewnessLogTransformer(skewness_threshold=1.0)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return pipeline


def get_feature_names(pipeline: Pipeline, X_train: pd.DataFrame) -> list:
    """
    Ön işleme sonrası kalan özellik adlarını döndürür (çıkarılan sabit özellikler hariç).
    """
    const_features = pipeline.named_steps["treat_skewness"].const_features_
    return [col for col in X_train.columns if col not in const_features]