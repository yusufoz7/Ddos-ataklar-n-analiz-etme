import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
#from src.preprocessing import SkewnessLogTransformer, build_pipeline, get_feature_names
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import io

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NetGuard — Ağ Saldırısı Tespit Sistemi",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark terminal-inspired background */
    .stApp {
        background-color: #0a0e1a;
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f1629;
        border-right: 1px solid #1e2d4a;
    }

    /* Metric cards */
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

    /* Section headers */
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

    /* Prediction badge */
    .badge-ddos {
        background: rgba(255, 68, 68, 0.15);
        color: #ff6b6b;
        border: 1px solid rgba(255, 68, 68, 0.3);
        padding: 3px 10px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-benign {
        background: rgba(0, 255, 136, 0.1);
        color: #00ff88;
        border: 1px solid rgba(0, 255, 136, 0.25);
        padding: 3px 10px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
    }

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #0f1629 0%, #0a1628 50%, #0d1f3c 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 40px 48px;
        margin-bottom: 32px;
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

    /* Upload area */
    [data-testid="stFileUploader"] {
        background: #0f1629;
        border: 1.5px dashed #1e3a5f;
        border-radius: 12px;
        padding: 8px;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        overflow: hidden;
    }

    /* Selectbox */
    [data-testid="stSelectbox"] > div > div {
        background: #0f1629;
        border: 1px solid #1e3a5f;
        color: #e2e8f0;
    }

    /* Divider */
    hr {
        border-color: #1e2d4a;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8"),
    margin=dict(t=40, b=40, l=40, r=40),
)

@st.cache_resource
def load_models():
    """Kendim eğittiğim modeli ve ön işleme hattını yükle."""
    try:
        pipeline = joblib.load(
            "models/preprocessing_pipeline_local.pkl"
        )
        model = joblib.load(
            "models/random_forest_local.pkl"
        )
        feature_columns = joblib.load(
            "models/feature_columns_local.pkl"
        )

        return pipeline, model, feature_columns

    except FileNotFoundError as e:
        st.error(f"Model dosyası bulunamadı: {e}")
        return None, None, None


def preprocess_and_predict(df_raw, pipeline, model, feature_columns):
    """CSV verilerini temizle, ön işle ve tahmin üret."""
    df = df_raw.copy()

    # Sütun isimlerini standartlaştır.
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    # Etiket sütunu varsa ayır.
    label_col = None
    for col in ["Label", "label"]:
        if col in df.columns:
            label_col = col
            break

    y_true = df[label_col].astype(str).str.strip() if label_col else None

    X = df.drop(columns=[label_col]) if label_col else df.copy()

    # Eğitimde bulunan bütün özelliklerin mevcut olduğundan emin ol.
    missing = [col for col in feature_columns if col not in X.columns]

    if missing:
        raise ValueError(
            f"CSV dosyasında {len(missing)} gerekli özellik eksik. "
            f"Örnek eksik sütunlar: {missing[:5]}"
        )

    # Eğitimdeki sütun sırasını aynen uygula.
    # CSV'deki fazladan sütunları kullanma.
    X = X[feature_columns].copy()

    # Özellikleri sayısal hâle getir.
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Sonsuz ve negatif değerleri eksik değer olarak ele al.
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X = X.mask(X < 0)

    # Eğitim sırasında öğrenilen ön işleme dönüşümlerini uygula.
    X_prepared = pipeline.transform(X)

    # Tahmin ve sınıf olasılıkları.
    y_pred = model.predict(X_prepared)
    y_prob = model.predict_proba(X_prepared)

    return y_pred, y_prob, y_true


def confusion_matrix_fig(y_true, y_pred):
    labels = ["BENIGN", "DDoS"]
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Tahmin: Normal", "Tahmin: DDoS"],
        y=["Gerçek: Normal", "Gerçek: DDoS"],
        colorscale=[[0, "#0a0e1a"], [0.5, "#1e3a5f"], [1, "#00d4ff"]],
        text=cm,
        texttemplate="%{text}",
        textfont=dict(size=20, family="JetBrains Mono", color="white"),
        showscale=False,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Karışıklık Matrisi", font=dict(size=13, color="#64748b")),
        height=320,
    )
    return fig


def distribution_fig(y_pred):
    counts = pd.Series(y_pred).map({"BENIGN": "Normal Trafik", "DDoS": "DDoS Saldırısı"}).value_counts()
    colors = {"Normal Trafik": "#00ff88", "DDoS Saldırısı": "#ff4444"}

    fig = go.Figure(go.Bar(
        x=counts.index.tolist(),
        y=counts.values.tolist(),
        marker_color=[colors.get(c, "#00d4ff") for c in counts.index],
        marker_line_width=0,
        text=counts.values,
        textposition="outside",
        textfont=dict(family="JetBrains Mono", color="#94a3b8"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Tahmin Dağılımı", font=dict(size=13, color="#64748b")),
        height=320,
        xaxis=dict(showgrid=False, color="#475569"),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4a", color="#475569"),
        bargap=0.4,
    )
    return fig


def confidence_fig(y_prob, y_pred):
    ddos_idx = 1  # DDoS is index 1
    conf = y_prob[:, ddos_idx]
    is_ddos = y_pred == "DDoS"

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=conf[~is_ddos],
        name="Normal Trafik",
        marker_color="rgba(0,255,136,0.5)",
        nbinsx=40,
    ))
    fig.add_trace(go.Histogram(
        x=conf[is_ddos],
        name="DDoS Saldırısı",
        marker_color="rgba(255,68,68,0.5)",
        nbinsx=40,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Güven Dağılımı (DDoS olasılığı)", font=dict(size=13, color="#64748b")),
        height=320,
        barmode="overlay",
        xaxis=dict(title="DDoS Olasılığı", showgrid=False, color="#475569"),
        yaxis=dict(title="Kayıt Sayısı", showgrid=True, gridcolor="#1e2d4a", color="#475569"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2d4a"),
    )
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 24px 0;'>
        <div style='font-family: JetBrains Mono, monospace; font-size: 11px; color: #00d4ff; letter-spacing: 0.15em;'>
            NETGUARD v1.0
        </div>
        <div style='font-size: 18px; font-weight: 700; color: #f1f5f9; margin-top: 4px;'>
            🛡️ Saldırı Tespit Paneli
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Kullanılan Model**")
    st.write("Random Forest — Özel eğitilmiş model")

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 12px; color: #475569; line-height: 1.8;'>
        <div style='color: #64748b; font-weight: 600; margin-bottom: 8px;'>Dataset</div>
        CIC-IDS2017 — Cuma DDoS Verisi<br>
        223.112 kayıt · 78 özellik<br><br>
        <div style='color: #64748b; font-weight: 600; margin-bottom: 8px;'>Saldırı Türü</div>
        DDoS (Dağıtık Hizmet Engelleme)<br><br>
        <div style='color: #64748b; font-weight: 600; margin-bottom: 8px;'>En Başarılı Model</div>
        Random Forest · F1 ≈ 99.99%
    </div>
    """, unsafe_allow_html=True)


# ── Main ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <div class='hero-title'>Ağ <span>Saldırısı Tespit Sistemi</span></div>
    <p class='hero-sub'>CIC-IDS2017 biçimindeki ağ trafiği dosyalarını yükleyerek DDoS saldırılarını analiz edin · Makine öğrenmesi</p>
</div>
""", unsafe_allow_html=True)

# Load models
pipeline, model, feature_columns = load_models()

if pipeline is None or model is None or feature_columns is None:
    st.error(
        "Model dosyaları yüklenemedi. "
        "models klasöründeki yerel model dosyalarını kontrol edin."
    )
    st.stop()

# File upload
st.markdown("<div class='section-header'>Ağ Trafiği Verisi Yükle</div>", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Ağ trafiğine ait CSV dosyasını yükleyin (CIC-IDS2017 biçimi)",
    type=["csv"],
    label_visibility="collapsed",
)

if uploaded_file is None:
    st.markdown("""
    <div style='text-align:center; padding: 60px 20px; color: #334155;'>
        <div style='font-size: 48px; margin-bottom: 16px;'>📡</div>
        <div style='font-size: 15px; font-weight: 500; color: #475569;'>Analize başlamak için bir CSV dosyası yükleyin</div>
        <div style='font-size: 13px; color: #334155; margin-top: 8px;'>
            Beklenen biçim: CIC-IDS2017 ağ akışı özellikleri
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Analiz Sonuçları ───────────────────────────────────────────────────────────────────
try:
    with st.spinner("Ağ trafiği analiz ediliyor..."):
        df_raw = pd.read_csv(uploaded_file)

        y_pred, y_prob, y_true = preprocess_and_predict(
            df_raw,
            pipeline,
            model,
            feature_columns,
        )

except Exception as e:
    st.error(f"CSV dosyası analiz edilemedi: {e}")
    st.stop()

total = len(y_pred)
n_ddos = (y_pred == "DDoS").sum()
n_benign = (y_pred == "BENIGN").sum()
threat_pct = n_ddos / total * 100

# ── Metric cards ───────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Genel Bakış</div>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Toplam Ağ Akışı</div>
        <div class='metric-value'>{total:,}</div>
        <div class='metric-sub'>analiz edilen kayıt</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='metric-card threat'>
        <div class='metric-label'>Tespit Edilen DDoS</div>
        <div class='metric-value' style='color:#ff6b6b'>{n_ddos:,}</div>
        <div class='metric-sub'>{threat_pct:.1f}toplam trafiğin yüzdesi</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class='metric-card safe'>
        <div class='metric-label'>Normal Ağ Trafiği</div>
        <div class='metric-value' style='color:#00ff88'>{n_benign:,}</div>
        <div class='metric-sub'>{100-threat_pct:.1f}toplam trafiğin yüzdesi</div>
    </div>""", unsafe_allow_html=True)

with c4:
    avg_conf = y_prob.max(axis=1).mean() * 100
    st.markdown(f"""
    <div class='metric-card accuracy'>
        <div class='metric-label'>Ortalama Güven</div>
        <div class='metric-value' style='color:#a78bfa'>{avg_conf:.1f}%</div>
        <div class='metric-sub'>Random Forest</div>
    </div>""", unsafe_allow_html=True)

# ── Charts ─────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Analiz Sonuçları</div>", unsafe_allow_html=True)

if y_true is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(confusion_matrix_fig(y_true, y_pred), use_container_width=True)
    with col2:
        st.plotly_chart(distribution_fig(y_pred), use_container_width=True)
else:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(distribution_fig(y_pred), use_container_width=True)
    with col2:
        st.plotly_chart(confidence_fig(y_prob, y_pred), use_container_width=True)

# Confidence histogram always shown if labels present
if y_true is not None:
    st.plotly_chart(confidence_fig(y_prob, y_pred), use_container_width=True)

# ── Predictions table ──────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Tahmin Örnekleri</div>", unsafe_allow_html=True)

results_df = df_raw.copy()
results_df["Tahmin"] = pd.Series(y_pred).map({"BENIGN": "Normal Trafik", "DDoS": "DDoS Saldırısı"})
results_df["DDoS_Güven_Skoru"] = (y_prob[:, 1] * 100).round(2)
results_df["Normal_Güven_Skoru"] = (y_prob[:, 0] * 100).round(2)

display_cols = ["Tahmin", "DDoS_Güven_Skoru", "Normal_Güven_Skoru"]
ek_sutunlar = {
    "Flow_Duration": "Akış Süresi",
    "Total_Fwd_Packets": "İleri Yönlü Paket Sayısı",
    "Total_Backward_Packets": "Geri Yönlü Paket Sayısı",
    "Flow_Bytes/s": "Saniyedeki Bayt Sayısı",
}
for kaynak_sutun, turkce_sutun in ek_sutunlar.items():
    if kaynak_sutun in results_df.columns:
        results_df.rename(columns={kaynak_sutun: turkce_sutun}, inplace=True)
        display_cols.append(turkce_sutun)

st.dataframe(
    results_df[display_cols].head(50),
    use_container_width=True,
    height=300,
)

# ── Download ───────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Dışa Aktarma</div>", unsafe_allow_html=True)

csv_buffer = io.StringIO()
results_df.to_csv(csv_buffer, index=False)

st.download_button(
    label="⬇️ Tüm Tahmin Sonuçlarını İndir",
    data=csv_buffer.getvalue(),
    file_name="tahmin_sonuclari.csv",
    mime="text/csv",
)