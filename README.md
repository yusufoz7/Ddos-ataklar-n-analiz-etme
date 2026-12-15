NetGuard — Çoklu Veri Seti Tabanlı DDoS Saldırı Tespit Sistemi
================================================================

NetGuard, farklı DDoS saldırı türlerini tek bir merkezi makine öğrenmesi modeli altında genelleştirmek amacıyla geliştirilmiş, Stratified 5-Fold Cross-Validation ile doğrulanmış ve Streamlit tabanlı canlı trafik analizi sunan bir Ağ Saldırısı Tespit Sistemidir (NIDS).


MİMARİ VE DENEYSEL KURGU
----------------------------------------------------------------
Model, port numarası ve IP adresi gibi ezbere dayalı meta verilerden arındırılmış 76 ortak ağ akışı özelliği üzerinde eğitilmiştir:

Eğitim Havuzu (3 Ana Veri Seti):
1. CIC-IDS2017 (Friday-WorkingHours-Afternoon-DDos) — LOIC HTTP/TCP Flood
2. CIC-DDoS2019 (Mendeley Dataset) — Çoklu Reflection / Hacimsel DDoS
3. CIC-DDoS2019 (Syn-training) — TCP SYN Flood

Kör Test Seti (Blind Test — Eğitim Dışı):
4. CIC-DDoS2019 (UDP-testing) — Canlı modelin eğitimine dahil edilmeyen görülmemiş UDP Flood test verisi.


ÖNE ÇIKAN ÖZELLİKLER
----------------------------------------------------------------
- Veri Sızıntısız (Zero Data Leakage) Ön İşleme Hattı: Flow ID, Timestamp, kaynak/hedef IP ve port sütunları temizlenir; tekrarlayan kayıtlar elenir ve yüksek çarpıklığa sahip ağ metriklerine SkewnessLogTransformer ile logaritmik dönüşüm uygulanır.
- Canlı Ağ Trafiği Analizi (Sekme 1): Yüklenen CIC biçimli CSV dosyaları için karışıklık matrisi, tahmin dağılımı, olasılık güven histogramı ve otomatik Türkçe siber güvenlik durum değerlendirmesi üretir.
- Model Doğrulama & Cross-Validation Paneli (Sekme 2): 4 veri setinin tekil ve birleşik havuzdaki Accuracy, Precision, Recall, F1-Score ve 5-Fold CV sonuçlarını karşılaştırmalı grafikler ve model kararlılık yorumuyla sunar.
- Tek Tıkla Rapor Dışa Aktarma: Tahmin sonuçları ve güven skorları CSV formatında indirilebilir.


PROJE YAPISI
----------------------------------------------------------------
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


KURULUM VE ÇALIŞTIRMA
----------------------------------------------------------------
1. Projeyi bilgisayarınıza indirin:
   git clone <https://github.com/yusufoz7/Ddos-ataklar-n-analiz-etme>
   cd NetworkIntrusionDetection-main

2. Sanal ortam oluşturun ve bağımlılıkları yükleyin:
   python -m venv .venv

   # Windows:
   .venv\Scripts\activate

   # Linux / macOS:
   source .venv/bin/activate

   pip install -r requirements.txt

3. Web arayüzünü başlatın:
   python -m streamlit run app.py

4. Canlı Test:
   Uygulama tarayıcıda açıldığında sample_data/ornek_trafik.csv dosyasını yükleyerek modelin eğitim aşamasında hiç görmediği UDP saldırı trafiği üzerindeki tespit performansını ve otomatik durum değerlendirmesini inceleyebilirsiniz.