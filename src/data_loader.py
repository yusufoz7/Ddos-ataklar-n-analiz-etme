import numpy as np
import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    """
    CICIDS2017 CSV dosyasını yükler ve temizlenmiş bir DataFrame döndürür.
    Sütun adı standartlaştırma, sonsuz değer, negatif değer ve tekrar eden satır temizliğini yapar.
    """
    df = pd.read_csv(filepath, low_memory=False)

    # Sütun adlarını standartlaştır
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    # Sonsuz değerleri eksik değere (NaN) çevir
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Sayısal sütunlardaki negatif değerleri maskele (NaN yap)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].mask(df[numeric_cols] < 0)

    # Tekrar eden satırları kaldır
    onceki_satir = df.shape[0]
    df.drop_duplicates(inplace=True)
    sonraki_satir = df.shape[0]
    print(f"{onceki_satir - sonraki_satir} adet tekrar eden satır silindi. Yeni boyut: {df.shape}")

    return df


def split_features_target(df: pd.DataFrame, target_col: str = "Label"):
    """
    DataFrame'i özellikler (X) ve hedef etiket (y) olarak ayırır.
    """
    if target_col not in df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: '{target_col}'")

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(str).str.strip()
    return X, y


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        veri = load_data(sys.argv[1])
        print("Veri boyutu:", veri.shape)
        print(veri["Label"].value_counts())