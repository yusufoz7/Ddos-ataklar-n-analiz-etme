import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_feature_importance(
    model,
    feature_names: list,
    top_n: int = 15,
    title: str = "Özellik Önemi (Feature Importance)",
    show: bool = True,
):
    """
    Ağaç tabanlı bir modeldeki en önemli ilk N özelliği yatay çubuk grafik olarak çizer.

    Parametreler
    ------------
    model         : Eğitilmiş ağaç tabanlı model (örn. RandomForestClassifier)
    feature_names : Ön işleme sonrası kalan özellik adları listesi
    top_n         : Gösterilecek en önemli özellik sayısı
    title         : Grafik başlığı
    show          : True ise grafiği ekranda gösterir
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError(
            "Modelde 'feature_importances_' niteliği bulunmuyor. Ağaç tabanlı bir model kullanın."
        )

    importances = model.feature_importances_
    top_n = min(top_n, len(importances))
    top_idx = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_n), importances[top_idx], color="steelblue")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in top_idx])
    ax.set_xlabel("Önem Skoru")
    ax.set_title(title)
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def get_top_features(model, feature_names: list, top_n: int = 15) -> pd.DataFrame:
    """
    En önemli ilk N özelliği ve önem skorlarını içeren bir DataFrame döndürür.

    Parametreler
    ------------
    model         : Eğitilmiş ağaç tabanlı model
    feature_names : Ön işleme sonrası kalan özellik adları listesi
    top_n         : Döndürülecek en önemli özellik sayısı

    Dönüş
    -----
    Azalan şekilde sıralanmış ['feature', 'importance'] sütunlu pd.DataFrame
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError(
            "Modelde 'feature_importances_' niteliği bulunmuyor. Ağaç tabanlı bir model kullanın."
        )

    importances = model.feature_importances_
    df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return df