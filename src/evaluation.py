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
    Eğitilmiş model için sınıflandırma raporunu yazdırır ve tahminleri döndürür.

    Parametreler
    ------------
    model      : Eğitilmiş sınıflandırıcı model
    X_test     : Ön işlemeden geçmiş test özellikleri
    y_test     : Gerçek test etiketleri
    model_name : Rapor başlığında gösterilecek model adı
    digits     : Ondalık basamak hassasiyeti
    """
    y_pred = model.predict(X_test)
    print(f"\n=== {model_name} — Sınıflandırma Raporu ===")
    print(classification_report(y_test, y_pred, digits=digits))
    return y_pred


def plot_confusion_matrix(
    y_test,
    y_pred,
    labels=None,
    title: str = "Karışıklık Matrisi",
    show: bool = True,
):
    """
    Etiketlenmiş karışıklık matrisi (confusion matrix) ısı haritasını çizer.

    Parametreler
    ------------
    y_test : Gerçek etiketler
    y_pred : Tahmin edilen etiketler
    labels : Sınıf adları listesi (None ise otomatik tespit edilir)
    title  : Grafik başlığı
    show   : True ise grafiği ekranda gösterir, False ise sadece Figure nesnesini döndürür
    """
    if labels is None:
        labels = sorted(set(y_test))

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Tahmin Edilen")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    fig.tight_layout()

    if show:
        plt.show()

    # İkili sınıflandırma için detaylı sayısal döküm
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"Doğru Negatif (BENIGN doğru):          {tn}")
        print(f"Yanlış Pozitif (BENIGN -> DDoS):       {fp}")
        print(f"Yanlış Negatif (Kaçırılan DDoS):       {fn}")
        print(f"Doğru Pozitif (DDoS doğru):            {tp}")

    return fig


def plot_learning_curve(
    model,
    X_train,
    y_train,
    model_name: str = "Model",
    cv: int = 5,
    show: bool = True,
):
    """
    Aşırı öğrenme (overfitting) veya yetersiz öğrenme (underfitting) teşhisi için öğrenme eğrisi çizer.

    Parametreler
    ------------
    model      : Eğitilmiş sınıflandırıcı model
    X_train    : Ön işlemeden geçmiş eğitim özellikleri
    y_train    : Eğitim etiketleri
    model_name : Grafik başlığında gösterilecek model adı
    cv         : Çapraz doğrulama (cross-validation) katman sayısı
    show       : True ise grafiği ekranda gösterir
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

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_sizes, train_mean, label="Eğitim Skoru", marker="o")
    ax.plot(train_sizes, val_mean, label="Doğrulama (Validation) Skoru", marker="o")
    ax.fill_between(
        train_sizes, train_scores.min(axis=1), train_scores.max(axis=1), alpha=0.1
    )
    ax.fill_between(
        train_sizes, val_scores.min(axis=1), val_scores.max(axis=1), alpha=0.1
    )
    ax.set_xlabel("Eğitim Veri Boyutu")
    ax.set_ylabel("Macro F1 Skoru")
    ax.set_title(f"Öğrenme Eğrisi — {model_name}")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def compare_models(models: dict, X_test, y_test):
    """
    Birden fazla modelin doğruluk (Accuracy) ve F1 skorlarını karşılaştırma tablosu olarak yazdırır.

    Parametreler
    ------------
    models : {model_adi: egitilmis_model} sözlüğü
    X_test : Ön işlemeden geçmiş test özellikleri
    y_test : Gerçek test etiketleri
    """
    print(f"\n{'Model':<25} {'Doğruluk':<12} {'F1 Macro':<12}")
    print("-" * 50)
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        print(f"{name:<25} {acc:<12.4f} {f1:<12.4f}")