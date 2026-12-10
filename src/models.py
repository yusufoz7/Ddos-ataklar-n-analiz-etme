import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(X_train, y_train, **kwargs) -> LogisticRegression:
    """
    Lojistik Regresyon (Logistic Regression) sınıflandırıcısını eğitir.

    Parametreler
    ------------
    X_train  : Ön işlemeden geçmiş eğitim özellikleri
    y_train  : Eğitim sınıf etiketleri
    **kwargs : LogisticRegression için ek hiperparametreler

    Dönüş
    -----
    Eğitilmiş LogisticRegression modeli
    """
    params = {"max_iter": 1000, "random_state": 42}
    params.update(kwargs)

    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    print("Lojistik Regresyon eğitimi tamamlandı.")
    return model


def train_random_forest(X_train, y_train, **kwargs) -> RandomForestClassifier:
    """
    Rastgele Orman (Random Forest) sınıflandırıcısını eğitir.

    Parametreler
    ------------
    X_train  : Ön işlemeden geçmiş eğitim özellikleri
    y_train  : Eğitim sınıf etiketleri
    **kwargs : RandomForestClassifier için ek hiperparametreler

    Dönüş
    -----
    Eğitilmiş RandomForestClassifier modeli
    """
    params = {"n_estimators": 100, "random_state": 42, "n_jobs": -1}
    params.update(kwargs)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    print("Random Forest eğitimi tamamlandı.")
    return model


def save_model(model, path: str):
    """Eğitilmiş modeli joblib kullanarak diske kaydeder."""
    joblib.dump(model, path)
    print(f"Model kaydedildi: {path}")


def load_model(path: str):
    """Diskten kaydedilmiş modeli yükler."""
    model = joblib.load(path)
    print(f"Model yüklendi: {path}")
    return model