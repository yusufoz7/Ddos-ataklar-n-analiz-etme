import io
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.data_loader import DROP_META_COLS, normalize_binary_labels, standardize_columns
from src.preprocessing import SkewnessLogTransformer

# joblib ile yükleme sırasında sınıf çözümleme güvenliği
sys.modules["__main__"].SkewnessLogTransformer = SkewnessLogTransformer

# ── Sayfa Yapılandırması ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="TrafikKalkanı — Ağ Saldırısı Tespit Sistemi",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Özel CSS ───────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0a0e1a;
        color: #e2e8f0;
    }

    .metric-card {
        background: linear-gradient(135deg, #0f1629 0%, #162040 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #00d4ff, #0066ff);
    }
    .metric-card.threat::before {
        background: linear-gradient(90deg, #ff4444, #ff6b00);
    }
    .metric-card.safe::before {
        background: linear-gradient(90deg, #00ff88, #00cc66);
    }
    .metric-card.accuracy::before {
        background: linear-gradient(90deg, #a855f7, #6366f1);
    }
    .metric-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 8px;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 32px;
        font-weight: 600;
        color: #f1f5f9;
        line-height: 1;
    }
    .metric-sub {
        font-size: 12px;
        color: #475569;
        margin-top: 6px;
    }

    .section-header {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #00d4ff;
        margin: 32px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #1e3a5f;
    }

    .ai-box {
        background: linear-gradient(135deg, #0f1629 0%, #131d38 100%);
        border: 1px solid #2b4c7e;
        border-left: 4px solid #00d4ff;
        border-radius: 12px;
        padding: 22px 26px;
        margin-top: 8px;
        line-height: 1.7;
        font-size: 15px;
        color: #e2e8f0;
    }

    .hero {
        background: linear-gradient(135deg, #0f1629 0%, #0a1628 50%, #0d1f3c 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 40px 48px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .hero::after {
        content: '01001001 01001110 01010100 01010010 01010101 01000100 01000101';
        position: absolute;
        bottom: 12px; right: 24px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9px;
        color: #1e3a5f;
        letter-spacing: 0.1em;
    }
    .hero-title {
        font-size: 36px;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0 0 8px 0;
        letter-spacing: -0.02em;
    }
    .hero-title span {
        background: linear-gradient(90deg, #00d4ff, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #64748b;
        font-size: 15px;
        margin: 0;
        font-weight: 400;
    }

    [data-testid="stFileUploader"] {
        background: #0f1629;
        border: 1.5px dashed #1e3a5f;
        border-radius: 12px;
        padding: 8px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        overflow: hidden;
    }

    hr {
        border-color: #1e2d4a;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ── Yardımcı Fonksiyonlar ──────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8"),
    margin=dict(t=40, b=40, l=40, r=40),
)


@st.cache_resource
def load_models():
    """Çoklu DDoS veri setleriyle eğitilmiş modeli, ön işleme hattını ve özellik listesini yükler."""
    try:
        pipeline = joblib.load("models/preprocessing_pipeline_local.pkl")
        model = joblib.load("models/random_forest_local.pkl")
        feature_columns = joblib.load("models/feature_columns_local.pkl")
        return pipeline, model, feature_columns
    except FileNotFoundError as e:
        st.error(f"Model dosyası bulunamadı: {e}")
        return None, None, None


def preprocess_and_predict(df_raw, pipeline, model, feature_columns):
    """CSV verilerini eğitimdeki load_data hattıyla birebir aynı biçimde temizler ve tahmin üretir."""
    df = standardize_columns(df_raw)

    cols_to_drop = [c for c in DROP_META_COLS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    label_col = next((col for col in ["Label", "label"] if col in df.columns), None)
    if label_col:
        df = df[df[label_col].astype(str).str.strip() != "Label"]
        df[label_col] = normalize_binary_labels(df[label_col])

    df = df.drop_duplicates().reset_index(drop=True)

    y_true = pd.Series(df[label_col], index=df.index) if label_col else None
    X = df.drop(columns=[label_col]) if label_col else df.copy()

    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0

    X = X[feature_columns].copy()

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X = X.mask(X < 0)

    X_prepared = pipeline.transform(X)
    y_pred = model.predict(X_prepared)
    y_prob = model.predict_proba(X_prepared)

    return y_pred, y_prob, y_true, df


def get_hidden_api_key() -> str:
    """Kullanıcıya sormadan arka planda tanımlı API anahtarını okur."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def call_gemini_silent(prompt: str) -> str:
    """Arka planda API anahtarı tanımlıysa Gemini ile yorum üretir, yoksa boş döner."""
    api_key = get_hidden_api_key()
    if not api_key:
        return ""
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        if response and response.text:
            return response.text.strip()
    except Exception:
        pass
    return ""


def generate_natural_evaluation(
    df_clean: pd.DataFrame,
    y_pred: np.ndarray,
    total: int,
    n_ddos: int,
    n_benign: int,
    threat_pct: float,
    avg_conf: float,
) -> str:
    """Yüklenen ağ trafiği analizi için sade ve insani değerlendirme metni üretir."""
    ddos_mask = y_pred == "DDoS"
    benign_mask = y_pred == "BENIGN"

    def col_mean(col_name: str, mask: np.ndarray) -> float:
        if col_name not in df_clean.columns or not mask.any():
            return 0.0
        s = pd.to_numeric(df_clean[col_name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        val = s[mask].mean()
        return float(val) if pd.notna(val) else 0.0

    ddos_pps = col_mean("Flow_Packets/s", ddos_mask)
    benign_pps = col_mean("Flow_Packets/s", benign_mask)
    ddos_bps = col_mean("Flow_Bytes/s", ddos_mask)
    ddos_syn = col_mean("SYN_Flag_Count", ddos_mask)
    ddos_fwd = col_mean("Total_Fwd_Packets", ddos_mask)
    benign_fwd = col_mean("Total_Fwd_Packets", benign_mask)

    ai_text = call_gemini_silent(
        f"""
Aşağıdaki ağ trafiği analiz sonuçlarını inceleyerek siber güvenlik yöneticisine veya teknik olmayan bir okuyucuya hitap eden, sade, akıcı ve insani bir dille 2 kısa paragraflık genel değerlendirme yaz. Sohbet dili veya soru kullanma, doğrudan durumu yorumla.

Veriler:
- Toplam Benzersiz Akış: {total:,}
- DDoS Saldırısı: {n_ddos:,} (%{threat_pct:.1f})
- Normal Trafik: {n_benign:,} (%{100 - threat_pct:.1f})
- Model Ortalama Güveni: %{avg_conf:.1f}
- Saldırı Paket Hızı Ortalaması: {ddos_pps:,.0f} paket/sn (Normal: {benign_pps:,.0f} paket/sn)
- Saldırı Bayt Yoğunluğu Ortalaması: {ddos_bps:,.0f} bayt/sn
- İleri Yönlü Paket Ortalaması: {ddos_fwd:,.1f} (Normal: {benign_fwd:,.1f})
- Ortalama SYN Bayrağı: {ddos_syn:.2f}
"""
    )
    if ai_text:
        return ai_text

    if n_ddos == 0:
        return (
            f"İncelenen <strong>{total:,}</strong> benzersiz ağ akışının tamamı normal kullanıcı trafiği olarak sınıflandırıldı ve "
            f"herhangi bir DDoS saldırı izine rastlanmadı. Modelin <strong>%{avg_conf:.1f}</strong> seviyesindeki yüksek güven oranı, "
            f"paket hızları ve bağlantı sürelerinin olağan sınırlar içinde seyrettiğini gösteriyor; ağ üzerinde acil bir müdahale gerektirmiyor."
        )

    if threat_pct >= 75:
        severity = "kritik düzeyde yoğun bir DDoS saldırı dalgası"
        action_note = (
            "Trafiğin büyük çoğunluğunun saldırı paketlerinden oluşması nedeniyle hedef sunucu kaynaklarının tükenme riski yüksek; "
            "güvenlik duvarında hız sınırlama (rate-limiting) ve şüpheli kaynak IP bloklarının acilen devreye alınması önerilir."
        )
    elif threat_pct >= 25:
        severity = "orta-yüksek şiddette aktif bir DDoS saldırısı"
        action_note = (
            "Normal kullanıcı istekleriyle saldırı paketlerinin iç içe geçtiği bu tabloda, meşru kullanıcıların hizmet kesintisi "
            "yaşamaması için anomali gösteren akışların filtrelenmesi ve trafik kısıtlama kurallarının uygulanması faydalı olacaktır."
        )
    else:
        severity = "düşük yoğunluklu veya başlangıç aşamasında bir DDoS girişimi"
        action_note = (
            "Saldırı trafiği genel hacmin küçük bir kısmını oluştursa da olası bir tırmanmaya karşı ilgili port ve protokollerin "
            "yakından izlenmesi önerilir."
        )

    if ddos_syn > 0.4:
        behavior_detail = (
            "Saldırı kayıtlarındaki yüksek SYN bayrağı oranı, bağlantıları yarı açık bırakarak sunucu belleğini doldurmayı hedefleyen "
            "bir <strong>SYN Flood</strong> karakteristiğine işaret ediyor."
        )
    elif ddos_pps > max(benign_pps * 2, 1000):
        behavior_detail = (
            f"Saldırı akışlarında saniyedeki paket hızının ortalama <strong>{ddos_pps:,.0f} paket/sn</strong> seviyesine fırlaması, "
            "bant genişliğini doldurmaya yönelik hacimsel (volumetric) bir trafik yüklemesi yaşandığını gösteriyor."
        )
    elif ddos_fwd > max(benign_fwd * 1.5, 5):
        behavior_detail = (
            f"Tek yönlü gönderilen paket ortalamasının <strong>{ddos_fwd:,.1f}</strong> seviyesine çıkması, hedef sisteme karşılıksız "
            "ve tekrarlı istek yağmuru gönderildiğini ortaya koyuyor."
        )
    else:
        behavior_detail = (
            "Paket boyutları ve akış sürelerindeki olağandışı dağılım, standart kullanıcı oturumlarından ayrışan otomatik bir trafik "
            "üretimine işaret ediyor."
        )

    return (
        f"Analiz edilen <strong>{total:,}</strong> benzersiz ağ akışının <strong>%{threat_pct:.1f}</strong>'ine karşılık gelen "
        f"<strong>{n_ddos:,}</strong> kayıt zararlı olarak tespit edildi; bu tablo ağ üzerinde {severity} bulunduğunu gösteriyor. "
        f"Modelin <strong>%{avg_conf:.1f}</strong> ortalama güvenle ayırdığı bu akışlarda {behavior_detail}<br><br>"
        f"{action_note}"
    )


def generate_validation_evaluation(report_df: pd.DataFrame, n_features: int) -> str:
    """Model doğrulama ve Cross-Validation sonuçları için insani genel değerlendirme üretir."""
    single_df = report_df.iloc[:-1]
    combined_row = report_df.iloc[-1]

    min_single_acc = float(single_df["Test Accuracy (%)"].min())
    max_single_acc = float(single_df["Test Accuracy (%)"].max())
    comb_samples = int(combined_row["Örnek Sayısı"])
    comb_acc = float(combined_row["Test Accuracy (%)"])
    comb_prec = float(combined_row["Precision (%)"])
    comb_rec = float(combined_row["Recall (%)"])
    comb_cv_str = str(combined_row["5-Fold CV Accuracy (%)"])
    comb_cv_f1 = float(combined_row["5-Fold CV F1 (%)"])

    ai_text = call_gemini_silent(
        f"""
Aşağıdaki makine öğrenmesi DDoS tespit modeli doğrulama sonuçlarını inceleyerek sade, akıcı ve insani bir dille 2 kısa paragraflık genel durum değerlendirmesi yaz. Modelin tutarlılığını, aşırı öğrenme (overfitting) yapıp yapmadığını ve gerçek dünya kullanımına uygunluğunu açıkla. Sohbet dili veya soru kullanma.

Doğrulama Tablosu:
{report_df.to_string(index=False)}
Ortak Özellik Sayısı: {n_features}
"""
    )
    if ai_text:
        return ai_text

    # Standart sapmayı CV metninden ayıkla
    std_val = 0.0
    if "±" in comb_cv_str:
        try:
            std_val = float(comb_cv_str.split("±")[1].strip())
        except ValueError:
            std_val = 0.0

    if std_val <= 0.15:
        stability_note = (
            f"5-Katlı Çapraz Doğrulama (5-Fold Cross-Validation) sonucunda elde edilen <strong>%{comb_cv_str}</strong> "
            f"doğruluk ve <strong>%{comb_cv_f1:.2f}</strong> F1 skoru, dilimler arası sapmanın son derece düşük kaldığını "
            "ve modelin veriyi ezberlemeden (overfitting yapmadan) tutarlı biçimde genelleme yaptığını kanıtlıyor."
        )
    else:
        stability_note = (
            f"5-Katlı Çapraz Doğrulama (5-Fold Cross-Validation) sonucunda model <strong>%{comb_cv_str}</strong> doğruluk "
            f"ve <strong>%{comb_cv_f1:.2f}</strong> F1 skoru elde ederek farklı veri bölümlerinde dengeli bir başarı sergiledi."
        )

    return (
        f"Model performansı incelendiğinde, değerlendirilen {len(single_df)} farklı saldırı veri setinin her biri kendi içinde "
        f"<strong>%{min_single_acc:.2f}</strong> ile <strong>%{max_single_acc:.2f}</strong> arasında yüksek doğrulukla "
        f"sınıflandırıldı. Tüm kaynakların birleştirildiği <strong>{comb_samples:,}</strong> örnekli ortak havuzda dahi "
        f"<strong>%{comb_acc:.2f}</strong> doğruluk, <strong>%{comb_prec:.2f}</strong> Precision ve "
        f"<strong>%{comb_rec:.2f}</strong> Recall oranlarının korunması; port numarası gibi ezbere dayalı meta veriler "
        f"çıkarıldıktan sonra kalan <strong>{n_features}</strong> ağ akışı özelliğinin farklı saldırı türlerini birbirine "
        f"karıştırmadan ayırt edebildiğini gösteriyor.<br><br>"
        f"{stability_note} Mevcut metrikler ışığında modelin hem yanlış alarm oranının ihmal edilebilir düzeyde olduğu hem de "
        f"ağ trafiği analizlerinde güvenle kullanılabilecek olgunluğa ulaştığı değerlendirilmektedir."
    )


def confusion_matrix_fig(y_true, y_pred):
    labels = ["BENIGN", "DDoS"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=["Tahmin: Normal", "Tahmin: DDoS"],
            y=["Gerçek: Normal", "Gerçek: DDoS"],
            colorscale=[[0, "#0a0e1a"], [0.5, "#1e3a5f"], [1, "#00d4ff"]],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=20, family="JetBrains Mono", color="white"),
            showscale=False,
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Karışıklık Matrisi", font=dict(size=13, color="#64748b")),
        height=320,
    )
    return fig


def distribution_fig(y_pred):
    counts = (
        pd.Series(y_pred)
        .map({"BENIGN": "Normal Trafik", "DDoS": "DDoS Saldırısı"})
        .value_counts()
    )
    colors = {"Normal Trafik": "#00ff88", "DDoS Saldırısı": "#ff4444"}

    fig = go.Figure(
        go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=[colors.get(c, "#00d4ff") for c in counts.index],
            marker_line_width=0,
            text=counts.values,
            textposition="outside",
            textfont=dict(family="JetBrains Mono", color="#94a3b8"),
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Tahmin Dağılımı", font=dict(size=13, color="#64748b")),
        height=320,
        xaxis=dict(showgrid=False, color="#475569"),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4a", color="#475569"),
        bargap=0.4,
    )
    return fig


def confidence_fig(y_prob, y_pred, ddos_idx: int):
    conf = y_prob[:, ddos_idx]
    is_ddos = y_pred == "DDoS"

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=conf[~is_ddos],
            name="Normal Trafik",
            marker_color="rgba(0,255,136,0.5)",
            nbinsx=40,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=conf[is_ddos],
            name="DDoS Saldırısı",
            marker_color="rgba(255,68,68,0.5)",
            nbinsx=40,
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="Güven Dağılımı (DDoS Olasılığı)", font=dict(size=13, color="#64748b")
        ),
        height=320,
        barmode="overlay",
        xaxis=dict(title="DDoS Olasılığı", showgrid=False, color="#475569"),
        yaxis=dict(title="Kayıt Sayısı", showgrid=True, gridcolor="#1e2d4a", color="#475569"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2d4a"),
    )
    return fig


def validation_comparison_fig(report_df: pd.DataFrame):
    """Tekil veri setleri ve birleşik havuz metriklerini karşılaştıran grafik."""
    fig = go.Figure()
    metrics = [
        ("Test Accuracy (%)", "#00d4ff"),
        ("Precision (%)", "#00ff88"),
        ("Recall (%)", "#a855f7"),
        ("5-Fold CV F1 (%)", "#f59e0b"),
    ]
    for col_name, color in metrics:
        if col_name in report_df.columns:
            fig.add_trace(
                go.Bar(
                    name=col_name,
                    x=report_df["Veri Seti / Kapsam"],
                    y=report_df[col_name],
                    marker_color=color,
                    text=report_df[col_name].apply(lambda v: f"%{v:.2f}"),
                    textposition="outside",
                    textfont=dict(size=11, family="JetBrains Mono", color="#cbd5e1"),
                )
            )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="Tekil Veri Setleri ve Birleşik Model Performans Karşılaştırması",
            font=dict(size=13, color="#64748b"),
        ),
        barmode="group",
        height=360,
        xaxis=dict(showgrid=False, color="#94a3b8"),
        yaxis=dict(
            title="Skor (%)",
            range=[98.5, 100.3],
            showgrid=True,
            gridcolor="#1e2d4a",
            color="#64748b",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ── Ana Ekran ──────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class='hero'>
    <div class='hero-title'>Ağ <span>Saldırısı Tespit Sistemi</span></div>
    <p class='hero-sub'>CIC ağ trafiği CSV dosyalarını yükleyerek DDoS saldırılarını analiz edin · Çoklu Veri Seti Modeli</p>
</div>
""",
    unsafe_allow_html=True,
)

# Modelleri yükle
pipeline, model, feature_columns = load_models()

if pipeline is None or model is None or feature_columns is None:
    st.error(
        "Model dosyaları yüklenemedi. Önce 'python train_model.py' komutunu çalıştırarak "
        "models klasöründeki *_local.pkl dosyalarını oluşturun."
    )
    st.stop()

# ── Sekmeler: Etkileşimli Analiz ve Akademik Doğrulama ────────────────────────
tab_analiz, tab_dogrulama = st.tabs(
    ["🛡️ Etkileşimli Ağ Trafiği Analizi", "📊 Model Doğrulama & Cross-Validation"]
)

# ==============================================================================
# SEKME 1: ETKİLEŞİMLİ AĞ TRAFİĞİ ANALİZİ
# ==============================================================================
with tab_analiz:
    st.markdown(
        "<div class='section-header'>Ağ Trafiği Verisi Yükle</div>", unsafe_allow_html=True
    )
    uploaded_file = st.file_uploader(
        "Ağ trafiğine ait CSV dosyasını yükleyin (CIC-IDS2017 / 2018 / 2019 biçimi)",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.markdown(
            """
        <div style='text-align:center; padding: 60px 20px; color: #334155;'>
            <div style='font-size: 48px; margin-bottom: 16px;'>📡</div>
            <div style='font-size: 15px; font-weight: 500; color: #475569;'>Analize başlamak için bir CSV dosyası yükleyin</div>
            <div style='font-size: 13px; color: #334155; margin-top: 8px;'>
                Beklenen biçim: CIC-IDS2017 / CSE-CIC-IDS2018 / CIC-DDoS2019 ağ akışı özellikleri
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    else:
        try:
            with st.spinner("Ağ trafiği analiz ediliyor..."):
                df_raw = pd.read_csv(uploaded_file, low_memory=False)
                y_pred, y_prob, y_true, df_clean = preprocess_and_predict(
                    df_raw,
                    pipeline,
                    model,
                    feature_columns,
                )
        except Exception as e:
            st.error(f"CSV dosyası analiz edilemedi: {e}")
            st.stop()

        classes_list = list(model.classes_)
        ddos_idx = classes_list.index("DDoS") if "DDoS" in classes_list else 1
        benign_idx = classes_list.index("BENIGN") if "BENIGN" in classes_list else 0

        total = len(y_pred)
        n_ddos = int((y_pred == "DDoS").sum())
        n_benign = int((y_pred == "BENIGN").sum())
        threat_pct = (n_ddos / total * 100) if total > 0 else 0.0
        avg_conf = y_prob.max(axis=1).mean() * 100

        # ── Metrik Kartları ────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Genel Bakış</div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(
                f"""
            <div class='metric-card'>
                <div class='metric-label'>Toplam Ağ Akışı</div>
                <div class='metric-value'>{total:,}</div>
                <div class='metric-sub'>analiz edilen kayıt</div>
            </div>""",
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                f"""
            <div class='metric-card threat'>
                <div class='metric-label'>Tespit Edilen DDoS</div>
                <div class='metric-value' style='color:#ff6b6b'>{n_ddos:,}</div>
                <div class='metric-sub'>%{threat_pct:.1f} toplam trafiğin yüzdesi</div>
            </div>""",
                unsafe_allow_html=True,
            )

        with c3:
            st.markdown(
                f"""
            <div class='metric-card safe'>
                <div class='metric-label'>Normal Ağ Trafiği</div>
                <div class='metric-value' style='color:#00ff88'>{n_benign:,}</div>
                <div class='metric-sub'>%{100 - threat_pct:.1f} toplam trafiğin yüzdesi</div>
            </div>""",
                unsafe_allow_html=True,
            )

        with c4:
            st.markdown(
                f"""
            <div class='metric-card accuracy'>
                <div class='metric-label'>Ortalama Güven</div>
                <div class='metric-value' style='color:#a78bfa'>%{avg_conf:.1f}</div>
                <div class='metric-sub'>Random Forest</div>
            </div>""",
                unsafe_allow_html=True,
            )

        # ── Grafikler ──────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Analiz Sonuçları</div>", unsafe_allow_html=True)

        if y_true is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(confusion_matrix_fig(y_true, y_pred), use_container_width=True)
            with col2:
                st.plotly_chart(distribution_fig(y_pred), use_container_width=True)
            st.plotly_chart(confidence_fig(y_prob, y_pred, ddos_idx), use_container_width=True)
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(distribution_fig(y_pred), use_container_width=True)
            with col2:
                st.plotly_chart(confidence_fig(y_prob, y_pred, ddos_idx), use_container_width=True)

        # ── Otomatik Genel Değerlendirme ───────────────────────────────────────
        st.markdown(
            "<div class='section-header'>Genel Değerlendirme</div>",
            unsafe_allow_html=True,
        )
        evaluation_text = generate_natural_evaluation(
            df_clean, y_pred, total, n_ddos, n_benign, threat_pct, avg_conf
        )
        st.markdown(f"<div class='ai-box'>{evaluation_text}</div>", unsafe_allow_html=True)

        # ── Dışa Aktarma ───────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Dışa Aktarma</div>", unsafe_allow_html=True)

        results_df = df_clean.copy()
        results_df["Tahmin"] = pd.Series(y_pred, index=results_df.index).map(
            {"BENIGN": "Normal Trafik", "DDoS": "DDoS Saldırısı"}
        )
        results_df["DDoS_Güven_Skoru"] = (y_prob[:, ddos_idx] * 100).round(2)
        results_df["Normal_Güven_Skoru"] = (y_prob[:, benign_idx] * 100).round(2)

        csv_buffer = io.StringIO()
        results_df.to_csv(csv_buffer, index=False)

        st.download_button(
            label="⬇️ Tüm Tahmin Sonuçlarını İndir",
            data=csv_buffer.getvalue(),
            file_name="tahmin_sonuclari.csv",
            mime="text/csv",
        )

# ==============================================================================
# SEKME 2: MODEL DOĞRULAMA & CROSS-VALIDATION RAPORU
# ==============================================================================
with tab_dogrulama:
    st.markdown(
        "<div class='section-header'>Akademik Doğrulama & 5-Fold Cross-Validation Sonuçları</div>",
        unsafe_allow_html=True,
    )

    report_path = "models/validation_report.csv"
    if os.path.exists(report_path):
        report_df = pd.read_csv(report_path)
        combined_row = report_df.iloc[-1]

        v1, v2, v3, v4 = st.columns(4)
        with v1:
            st.markdown(
                f"""
            <div class='metric-card'>
                <div class='metric-label'>Birleşik Havuz Örnek</div>
                <div class='metric-value'>{int(combined_row['Örnek Sayısı']):,}</div>
                <div class='metric-sub'>4 veri seti toplamı</div>
            </div>""",
                unsafe_allow_html=True,
            )
        with v2:
            st.markdown(
                f"""
            <div class='metric-card safe'>
                <div class='metric-label'>Birleşik Doğruluk</div>
                <div class='metric-value' style='color:#00ff88'>%{combined_row['Test Accuracy (%)']:.2f}</div>
                <div class='metric-sub'>%80 Eğitim / %20 Test</div>
            </div>""",
                unsafe_allow_html=True,
            )
        with v3:
            st.markdown(
                f"""
            <div class='metric-card accuracy'>
                <div class='metric-label'>5-Fold CV F1 Skoru</div>
                <div class='metric-value' style='color:#a78bfa'>%{combined_row['5-Fold CV F1 (%)']:.2f}</div>
                <div class='metric-sub'>Stratified 5-Katlı</div>
            </div>""",
                unsafe_allow_html=True,
            )
        with v4:
            st.markdown(
                f"""
            <div class='metric-card'>
                <div class='metric-label'>Ortak Özellik Uzayı</div>
                <div class='metric-value'>{len(feature_columns)}</div>
                <div class='metric-sub'>port-bağımsız ağ özelliği</div>
            </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<div class='section-header'>Karşılaştırmalı Deney Tablosu</div>", unsafe_allow_html=True)
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        st.plotly_chart(validation_comparison_fig(report_df), use_container_width=True)

        # ── Model Durumu Genel Değerlendirmesi ────────────────────────────────
        st.markdown(
            "<div class='section-header'>Model Durumu Değerlendirmesi</div>",
            unsafe_allow_html=True,
        )
        val_evaluation = generate_validation_evaluation(report_df, len(feature_columns))
        st.markdown(f"<div class='ai-box'>{val_evaluation}</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Dışa Aktarma</div>", unsafe_allow_html=True)
        rep_buffer = io.StringIO()
        report_df.to_csv(rep_buffer, index=False, encoding="utf-8-sig")
        st.download_button(
            label="⬇️ Doğrulama Raporunu CSV Olarak İndir",
            data=rep_buffer.getvalue(),
            file_name="ddos_model_dogrulama_raporu.csv",
            mime="text/csv",
        )
    else:
        st.warning(
            "Doğrulama raporu ('models/validation_report.csv') bulunamadı. "
            "Önce terminalde 'python train_model.py' komutunu çalıştırın."
        )