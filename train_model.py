
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.preprocessing import build_pipeline


# 1. Dosya yolları
DATA_PATH = Path("data/Friday-WorkingHours-Afternoon-DDos.csv")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

# 2. Veri setini oku
print("Veri seti okunuyor...")
df = pd.read_csv(DATA_PATH, low_memory=False)

# 3. Sütun adlarını standartlaştır
df.columns = df.columns.str.strip().str.replace(" ", "_")

# Etiket sütunu bulunmalı
if "Label" not in df.columns:
    raise ValueError("Label sütunu bulunamadı!")

# Notebook ile uyumlu olacak şekilde tekrarları kaldır
df.drop_duplicates(inplace=True)

# Sonsuz değerleri eksik değere çevir
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Negatif sayısal değerleri eksik değer olarak ele al
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].mask(df[numeric_cols] < 0)

# 4. Özellikleri ve hedef etiketi ayır
X = df.drop(columns=["Label"])
y = df["Label"].astype(str).str.strip()

if not set(y.unique()).issubset({"BENIGN", "DDoS"}):
    raise ValueError(f"Beklenmeyen etiketler: {y.unique()}")

print("Veri boyutu:", df.shape)
print("\nSınıf dağılımı:")
print(y.value_counts())

# 5. Eğitim ve test verilerini ayır
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nEğitim verisi:", X_train.shape)
print("Test verisi:", X_test.shape)

# 6. Ön işleme hattını yalnızca eğitim verisinde öğren
print("\nÖn işleme başlıyor...")
pipeline = build_pipeline()

X_train_prepared = pipeline.fit_transform(X_train)
X_test_prepared = pipeline.transform(X_test)

print("Ön işleme tamamlandı.")
print("İşlenmiş eğitim boyutu:", X_train_prepared.shape)

# 7. Random Forest modelini eğit
print("\nRandom Forest eğitiliyor...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train_prepared, y_train)

# 8. Daha önce eğitimde kullanılmamış test verisinde değerlendir
print("\nTest verisinde tahmin yapılıyor...")
y_pred = model.predict(X_test_prepared)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1:", round(f1_score(y_test, y_pred, average="macro"), 4))

print("\nSınıflandırma raporu:")
print(classification_report(y_test, y_pred, digits=4))

print("Karışıklık matrisi (satırlar gerçek, sütunlar tahmin):")
print("Sınıf sırası:", list(model.classes_))
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

# 9. Kendi modelimizi ayrı dosyalara kaydet
joblib.dump(
    pipeline,
    MODEL_DIR / "preprocessing_pipeline_local.pkl",
)
joblib.dump(
    model,
    MODEL_DIR / "random_forest_local.pkl",
)

print("\nEğitim tamamlandı.")
print("Model: models/random_forest_local.pkl")
print("Ön işleme: models/preprocessing_pipeline_local.pkl")
