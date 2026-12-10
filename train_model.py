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

from src.data_loader import load_multiple_datasets, split_features_target
from src.preprocessing import build_pipeline


# 1. Yalnızca yeni 2 eğitim veri seti (Friday 2017 hariç tutuldu)
TRAIN_FILES = [
    "data/Friday-WorkingHours-Afternoon-DDos.csv",
    "data/mendeley_dataset.csv",
    "data/Syn-training.csv",
]

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# 2. İki yeni veri setini yükle, sütunları eşleştir ve dengeli birleştir
print("Yeni eğitim veri setleri yükleniyor ve birleştiriliyor...")
df = load_multiple_datasets(
    TRAIN_FILES,
    max_samples_per_class=60000,
    random_state=42,
)

# 3. Özellikleri ve hedef etiketi ayır
X, y = split_features_target(df, target_col="Label")
feature_columns = X.columns.tolist()

print("\nBirleştirilmiş Sınıf Dağılımı:")
print(y.value_counts())

# 4. Eğitim ve iç doğrulama verilerini ayır (%80 Eğitim / %20 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nEğitim verisi:", X_train.shape)
print("İç test verisi:", X_test.shape)

# 5. Ön işleme hattını yalnızca eğitim verisinde öğren
print("\nÖn işleme başlıyor...")
pipeline = build_pipeline()

X_train_prepared = pipeline.fit_transform(X_train)
X_test_prepared = pipeline.transform(X_test)

print("Ön işleme tamamlandı. İşlenmiş boyut:", X_train_prepared.shape)

# 6. Random Forest modelini eğit
print("\nRandom Forest modeli eğitiliyor...")
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=20,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train_prepared, y_train)

# 7. İç Test Seti Değerlendirmesi
print("\n=== İÇ TEST SETİ SONUÇLARI (%20 Ayrılmış Veri) ===")
y_pred = model.predict(X_test_prepared)
print("Doğruluk (Accuracy):", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1 Skoru:", round(f1_score(y_test, y_pred, average="macro"), 4))
print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_pred, digits=4))
print("Karışıklık Matrisi:")
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

# 8. Yeni modeli ayrı dosyalar olarak kaydet (eski 2017 modelini ezmez)
joblib.dump(pipeline, MODEL_DIR / "preprocessing_pipeline_local.pkl")
joblib.dump(model, MODEL_DIR / "random_forest_local.pkl")
joblib.dump(feature_columns, MODEL_DIR / "feature_columns_local.pkl")

print("\nEğitim başarıyla tamamlandı.")
print("Kaydedilen dosyalar:")
print("- models/random_forest_multiddos.pkl")
print("- models/preprocessing_pipeline_multiddos.pkl")
print("- models/feature_columns_multiddos.pkl")