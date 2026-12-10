from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from src.data_loader import load_data, split_features_target
from src.preprocessing import build_pipeline


# 1. Dosya yolları
DATA_PATH = Path("data/Friday-WorkingHours-Afternoon-DDos.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# 2. Veri setini yükle ve temizle
print("Veri seti okunuyor ve temizleniyor...")
df = load_data(str(DATA_PATH))

# 3. Özellikleri ve hedef etiketi ayır
X, y = split_features_target(df, target_col="Label")

if not set(y.unique()).issubset({"BENIGN", "DDoS"}):
    raise ValueError(f"Beklenmeyen sınıf etiketleri tespit edildi: {y.unique()}")

print("Veri boyutu:", df.shape)
print("\nSınıf dağılımı:")
print(y.value_counts())

# 4. Eğitim ve test verilerini ayır
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nEğitim verisi:", X_train.shape)
print("Test verisi:", X_test.shape)

# 5. Ön işleme hattını yalnızca eğitim verisinde öğren
print("\nÖn işleme başlıyor...")
pipeline = build_pipeline()

X_train_prepared = pipeline.fit_transform(X_train)
X_test_prepared = pipeline.transform(X_test)

print("Ön işleme tamamlandı.")
print("İşlenmiş eğitim boyutu:", X_train_prepared.shape)

# 6. Random Forest modelini eğit
print("\nRandom Forest modeli eğitiliyor...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train_prepared, y_train)

# 7. Test verisinde değerlendir
print("\nTest verisinde tahmin yapılıyor...")
y_pred = model.predict(X_test_prepared)

print("\nDoğruluk (Accuracy):", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1 Skoru:", round(f1_score(y_test, y_pred, average="macro"), 4))

print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_pred, digits=4))

print("Karışıklık Matrisi (satırlar gerçek, sütunlar tahmin):")
print("Sınıf sırası:", list(model.classes_))
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

# 8. Modeli, ön işleme hattını ve beklenen sütun listesini kaydet
joblib.dump(pipeline, MODEL_DIR / "preprocessing_pipeline_local.pkl")
joblib.dump(model, MODEL_DIR / "random_forest_local.pkl")
joblib.dump(X_train.columns.tolist(), MODEL_DIR / "feature_columns_local.pkl")

print("\nEğitim başarıyla tamamlandı.")
print("Model: models/random_forest_local.pkl")
print("Ön işleme hattı: models/preprocessing_pipeline_local.pkl")
print("Özellik sütunları: models/feature_columns_local.pkl")