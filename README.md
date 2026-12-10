# Ağ Saldırı Tespit Sistemi (DDoS Detection System)
> CICIDS2017 veri seti kullanılarak DDoS saldırılarını tespit eden uçtan uca makine öğrenmesi ve web analiz sistemi

## Genel Bakış

Bu proje, normal ağ trafiği (`BENIGN`) ile dağıtık hizmet reddi saldırılarını (`DDoS`) birbirinden ayıran ikili sınıflandırma (binary classification) tabanlı bir makine öğrenmesi sistemidir. Ham verinin keşfinden (EDA) ön işleme hattına, model eğitiminden kullanıcı arayüzü üzerinden canlı CSV analizine kadar tüm aşamaları modüler bir yapıda sunar.

## Veri Seti

- **Kaynak:** [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) — Canadian Institute for Cybersecurity
- **Kullanılan Dosya:** `Friday-WorkingHours-Afternoon-DDos.csv`
- **Boyut:** ~223.000 ağ akışı kaydı, 78 özellik + 1 hedef etiket (`Label`)
- **Sınıflar:** `BENIGN` (Normal Trafik) ve `DDoS` (Saldırı Trafiği)
- **Sınıf Dağılımı:** ~%57 DDoS / ~%43 BENIGN

## Proje Mimarisi

```text
NetworkIntrusionDetection/
├── data/
│   └── Friday-WorkingHours-Afternoon-DDos.csv   # Ham CICIDS2017 veri seti
├── models/
│   ├── feature_columns_local.pkl                # Eğitimde kullanılan beklenen sütun sırası
│   ├── preprocessing_pipeline_local.pkl         # Eğitilmiş ön işleme hattı
│   └── random_forest_local.pkl                  # Eğitilmiş Random Forest modeli
├── notebooks/
│   └── eda.ipynb                                # Keşifsel veri analizi ve deneysel çalışmalar
├── src/
│   ├── __init__.py
│   ├── data_loader.py                           # Veri yükleme ve temel temizlik fonksiyonları
│   ├── preprocessing.py                         # SkewnessLogTransformer ve ön işleme pipeline'ı
│   ├── models.py                                # Model eğitim, kaydetme ve yükleme yardımcıları
│   ├── evaluation.py                            # Sınıflandırma raporu, karışıklık matrisi ve öğrenme eğrileri
│   └── feature_importance.py                    # Ağaç tabanlı modeller için özellik önemi analizi
├── app.py                                       # Streamlit tabanlı etkileşimli analiz arayüzü
├── train_model.py                               # Model eğitim ve doğrulama betiği
├── requirements.txt                             # Proje bağımlılıkları
└── README.md