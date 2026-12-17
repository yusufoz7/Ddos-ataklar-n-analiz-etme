# TrafikKalkanı — Çoklu Veri Seti Tabanlı DDoS Saldırı Tespit Sistemi

TrafikKalkanı, farklı DDoS saldırı türlerini tek bir merkezi makine öğrenmesi modeli altında genelleştirmek amacıyla geliştirilmiş, Stratified 5-Fold Cross-Validation ile doğrulanmış; yüklenen ağ akış kayıtlarını (CSV) web arayüzü üzerinden anlık olarak analiz eden bir Ağ Saldırısı Tespit Sistemidir

## Mimari ve Deneysel Kurgu

Model, port numarası ve IP adresi gibi ezbere dayalı meta verilerden arındırılmış 76 ortak ağ akışı özelliği üzerinde eğitilmiştir:

* **Eğitim Havuzu (3 Ana Veri Seti):**
  1. CIC-IDS2017 (Friday-WorkingHours-Afternoon-DDos) — LOIC HTTP/TCP Flood
  2. CIC-DDoS2019 (Mendeley Dataset) — Çoklu Reflection / Hacimsel DDoS
  3. CIC-DDoS2019 (Syn-training) — TCP SYN Flood

* **Kör Test Seti (Blind Test — Eğitim Dışı):**
  4. CIC-DDoS2019 (UDP-testing) — Canlı modelin eğitimine dahil edilmeyen görülmemiş UDP Flood test verisi.

## Öne Çıkan Özellikler

* **Veri Sızıntısız (Zero Data Leakage) Ön İşleme Hattı:** Flow ID, Timestamp, kaynak/hedef IP ve port sütunları temizlenir; tekrarlayan kayıtlar elenir ve yüksek çarpıklığa sahip ağ metriklerine SkewnessLogTransformer ile logaritmik dönüşüm uygulanır.
* **Ağ Trafiği Analizi (Sekme 1):** Yüklenen CIC biçimli CSV dosyaları için karışıklık matrisi, tahmin dağılımı, olasılık güven histogramı ve otomatik Türkçe siber güvenlik durum değerlendirmesi üretir.
* **Model Doğrulama & Cross-Validation Paneli (Sekme 2):** 4 veri setinin tekil ve birleşik havuzdaki Accuracy, Precision, Recall, F1-Score ve 5-Fold CV sonuçlarını karşılaştırmalı grafikler ve model kararlılık yorumuyla sunar.
* **Tek Tıkla Rapor Dışa Aktarma:** Tahmin sonuçları ve güven skorları CSV formatında indirilebilir.

## Proje Yapısı

```text
├── app.py                  # Streamlit web arayüzü (Canlı Analiz + Doğrulama & CV Paneli)
├── train_model.py          # 3 veri setli model eğitimi ve 4 veri setli 5-Fold CV doğrulama betiği
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Sütun standardizasyonu, ikili etiket normalizasyonu ve tekilleştirme
│   └── preprocessing.py    # Scikit-learn uyumlu özel ön işleme boru hattı
├── models/
│   ├── random_forest_local.pkl          # Eğitilmiş merkezi Random Forest modeli
│   ├── preprocessing_pipeline_local.pkl # Kaydedilmiş ön işleme hattı
│   ├── feature_columns_local.pkl        # Ortak 76 ağ özelliği listesi
│   └── validation_report.csv            # 5-Fold Cross-Validation doğrulama raporu
├── sample_data/
│   └── ornek_trafik.csv    # Arayüzü hızlı test etmek için kör test örnek verisi
├── requirements.txt        # Temel Python bağımlılıkları
└── README.md               # Proje dokümantasyonu
```

## Kurulum ve Çalıştırma

Not: Önerilen Python sürümü: Python 3.10 – 3.12

1. **Projeyi bilgisayarınıza indirin:**

```bash
git clone https://github.com/yusufoz7/Ddos-ataklar-n-analiz-etme.git
cd Ddos-ataklar-n-analiz-etme
```

2. **Sanal ortam oluşturun ve bağımlılıkları yükleyin:**

```bash
python -m venv .venv

# Windows (Betik izni hatası alırsanız önce alttaki satırı çalıştırın):
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.venv\Scripts\activate

# Windows:
.venv\Scripts\activate.bat

# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

3. **Web arayüzünü başlatın:**

```bash
python -m streamlit run app.py
```

> **Opsiyonel — LLM Güvenlik Asistanını Aktifleştirme:**
> Uygulama varsayılan olarak ek bir yapılandırma gerektirmeden çalışır. Yapay zeka destekli trafik analiz yorumlarını da görmek isterseniz, `streamlit run` komutundan önce terminalde kendi Google Gemini API anahtarınızı ortam değişkeni olarak tanımlayabilirsiniz:
> * **Windows (PowerShell):** `$env:GEMINI_API_KEY="key_giriniz"`
> * **Windows (CMD):** `set GEMINI_API_KEY=key_giriniz`
> * **Linux / macOS:** `export GEMINI_API_KEY="key_giriniz"`

4. **Canlı Test:**
   Uygulama tarayıcıda açıldığında `sample_data/ornek_trafik.csv` dosyasını yükleyerek modelin eğitim aşamasında hiç görmediği UDP saldırı trafiği üzerindeki tespit performansını ve otomatik durum değerlendirmesini inceleyebilirsiniz.   