import numpy as np
import pandas as pd

# 2018 (CSE-CIC-IDS2018) ve 2019 (CIC-DDoS2019) sütun adlarını
# temel 2017 (CIC-IDS2017) şemasına eşleyen sözlük
COLUMN_ALIASES = {
    # 2019 (Mendeley / CIC-DDoS2019) eşleştirmeleri
    "Avg_Packet_Size": "Average_Packet_Size",
    "Packet_Length_Max": "Max_Packet_Length",
    "Packet_Length_Min": "Min_Packet_Length",
    "Fwd_Packets_Length_Total": "Total_Length_of_Fwd_Packets",
    "Bwd_Packets_Length_Total": "Total_Length_of_Bwd_Packets",
    "Init_Fwd_Win_Bytes": "Init_Win_bytes_forward",
    "Init_Bwd_Win_Bytes": "Init_Win_bytes_backward",
    "Fwd_Act_Data_Packets": "act_data_pkt_fwd",
    "Fwd_Seg_Size_Min": "min_seg_size_forward",
    # 2018 (CSE-CIC-IDS2018) kısaltma eşleştirmeleri
    "Dst_Port": "Destination_Port",
    "Tot_Fwd_Pkts": "Total_Fwd_Packets",
    "Tot_Bwd_Pkts": "Total_Backward_Packets",
    "TotLen_Fwd_Pkts": "Total_Length_of_Fwd_Packets",
    "TotLen_Bwd_Pkts": "Total_Length_of_Bwd_Packets",
    "Fwd_Pkt_Len_Max": "Fwd_Packet_Length_Max",
    "Fwd_Pkt_Len_Min": "Fwd_Packet_Length_Min",
    "Fwd_Pkt_Len_Mean": "Fwd_Packet_Length_Mean",
    "Fwd_Pkt_Len_Std": "Fwd_Packet_Length_Std",
    "Bwd_Pkt_Len_Max": "Bwd_Packet_Length_Max",
    "Bwd_Pkt_Len_Min": "Bwd_Packet_Length_Min",
    "Bwd_Pkt_Len_Mean": "Bwd_Packet_Length_Mean",
    "Bwd_Pkt_Len_Std": "Bwd_Packet_Length_Std",
    "Flow_Byts/s": "Flow_Bytes/s",
    "Flow_Pkts/s": "Flow_Packets/s",
    "Fwd_IAT_Tot": "Fwd_IAT_Total",
    "Bwd_IAT_Tot": "Bwd_IAT_Total",
    "Fwd_Header_Len": "Fwd_Header_Length",
    "Bwd_Header_Len": "Bwd_Header_Length",
    "Fwd_Pkts/s": "Fwd_Packets/s",
    "Bwd_Pkts/s": "Bwd_Packets/s",
    "Pkt_Len_Min": "Min_Packet_Length",
    "Pkt_Len_Max": "Max_Packet_Length",
    "Pkt_Len_Mean": "Packet_Length_Mean",
    "Pkt_Len_Std": "Packet_Length_Std",
    "Pkt_Len_Var": "Packet_Length_Variance",
    "FIN_Flag_Cnt": "FIN_Flag_Count",
    "SYN_Flag_Cnt": "SYN_Flag_Count",
    "RST_Flag_Cnt": "RST_Flag_Count",
    "PSH_Flag_Cnt": "PSH_Flag_Count",
    "ACK_Flag_Cnt": "ACK_Flag_Count",
    "URG_Flag_Cnt": "URG_Flag_Count",
    "CWE_Flag_Count": "CWE_Flag_Count",
    "ECE_Flag_Cnt": "ECE_Flag_Count",
    "Pkt_Size_Avg": "Average_Packet_Size",
    "Fwd_Seg_Size_Avg": "Avg_Fwd_Segment_Size",
    "Bwd_Seg_Size_Avg": "Avg_Bwd_Segment_Size",
    "Fwd_Byts/b_Avg": "Fwd_Avg_Bytes/Bulk",
    "Fwd_Pkts/b_Avg": "Fwd_Avg_Packets/Bulk",
    "Fwd_Blk_Rate_Avg": "Fwd_Avg_Bulk_Rate",
    "Bwd_Byts/b_Avg": "Bwd_Avg_Bytes/Bulk",
    "Bwd_Pkts/b_Avg": "Bwd_Avg_Packets/Bulk",
    "Bwd_Blk_Rate_Avg": "Bwd_Avg_Bulk_Rate",
    "Subflow_Fwd_Pkts": "Subflow_Fwd_Packets",
    "Subflow_Fwd_Byts": "Subflow_Fwd_Bytes",
    "Subflow_Bwd_Pkts": "Subflow_Bwd_Packets",
    "Subflow_Bwd_Byts": "Subflow_Bwd_Bytes",
    "Init_Fwd_Win_Byts": "Init_Win_bytes_forward",
    "Init_Bwd_Win_Byts": "Init_Win_bytes_backward",
    "Fwd_Act_Data_Pkts": "act_data_pkt_fwd",
    "Fwd_Seg_Size_Min": "min_seg_size_forward",
}

# Eğitim ve tahminde kullanılmayacak kimlik/meta ve ikincil etiket sütunları
DROP_META_COLS = {
    "Unnamed:_0",
    "Flow_ID",
    "Source_IP",
    "Src_IP",
    "Source_Port",
    "Src_Port",
    "Destination_IP",
    "Dst_IP",
    "Destination_Port",  # Port numarasına aşırı bağlanmayı önlemek için çıkarıldı
    "Timestamp",
    "SimillarHTTP",
    "Inbound",
    "Fwd_Header_Length.1",
    "Class",
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sütun isimlerindeki boşlukları temizler, farklı CIC sürümlerindeki eş anlamlı
    sütunları standart isimlere dönüştürür, 'label' sütununu 'Label' yapar ve meta sütunları çıkarır.
    """
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "_")
    df.rename(columns=COLUMN_ALIASES, inplace=True)

    # Sadece büyük/küçük harf farkı olan 'label' sütununu 'Label' yap
    if "Label" not in df.columns:
        for col in df.columns:
            if col.lower() == "label":
                df.rename(columns={col: "Label"}, inplace=True)
                break

    # Meta ve ikincil etiket ('Class') sütunlarını çıkar
    cols_to_drop = [col for col in DROP_META_COLS if col in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    # Tekrarlanan sütun isimleri oluşursa ilkini tut
    df = df.loc[:, ~df.columns.duplicated()]

    return df


def normalize_binary_labels(series: pd.Series) -> pd.Series:
    """
    BENIGN/Benign etiketlerini 'BENIGN' olarak standartlaştırır;
    diğer tüm DDoS saldırı varyasyonlarını (Syn, DrDoS_UDP, TFTP vb.) 'DDoS' yapar.
    """
    cleaned = series.astype(str).str.strip()
    return np.where(cleaned.str.upper() == "BENIGN", "BENIGN", "DDoS")


def load_data(
    filepath: str,
    binary_ddos: bool = True,
    max_samples_per_class: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    CICIDS2017 / CIC-DDoS2019 / CSE-CIC-IDS2018 CSV dosyasını yükler ve temizler.
    """
    df = pd.read_csv(filepath, low_memory=False)
    df = standardize_columns(df)

    # Veri içine karışan tekrar başlık satırlarını temizle
    if "Label" in df.columns:
        df = df[df["Label"].astype(str).str.strip() != "Label"]

    # Etiket sütunu dışındaki tüm sütunları sayısal tipe zorla
    feature_cols = [col for col in df.columns if col != "Label"]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sonsuz değerleri eksik değere (NaN) çevir
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Sayısal sütunlardaki negatif değerleri maskele (NaN yap)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].mask(df[numeric_cols] < 0)

    # Tekrar eden satırları kaldır
    onceki_satir = df.shape[0]
    df.drop_duplicates(inplace=True)
    sonraki_satir = df.shape[0]
    print(
        f"[{filepath}] {onceki_satir - sonraki_satir} tekrar silindi. Boyut: {df.shape}"
    )

    # İkili DDoS etiketi normalizasyonu
    if binary_ddos and "Label" in df.columns:
        df["Label"] = normalize_binary_labels(df["Label"])

    # Sınıf başına maksimum örnek sınırı
    # Sınıf başına maksimum örnek sınırı (Pandas 2.2+ uyumlu güvenli örnekleme)
    if max_samples_per_class is not None and "Label" in df.columns:
        sampled_parts = []
        for _, group in df.groupby("Label"):
            sampled_parts.append(
                group.sample(
                    n=min(len(group), max_samples_per_class),
                    random_state=random_state,
                )
            )
        df = pd.concat(sampled_parts, ignore_index=True)

    return df


def load_multiple_datasets(
    filepaths: list[str],
    max_samples_per_class: int | None = 60000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Birden fazla CSV veri setini yükler, ortak özellik sütunlarında hizalar ve birleştirir.
    """
    dfs = []
    for path in filepaths:
        df_part = load_data(
            path,
            binary_ddos=True,
            max_samples_per_class=max_samples_per_class,
            random_state=random_state,
        )
        dfs.append(df_part)

    # Tüm veri setlerinde ortak olan sütunları bul
    common_cols = sorted(list(set.intersection(*(set(d.columns) for d in dfs))))
    if "Label" not in common_cols:
        raise ValueError(
            f"Veri setlerinde ortak 'Label' sütunu bulunamadı! "
            f"Mevcut sütun kontrolü: {[ 'Label' in d.columns for d in dfs ]}"
        )

    # Label sütununu sona al
    feature_cols = [c for c in common_cols if c != "Label"]
    ordered_cols = feature_cols + ["Label"]

    combined_df = pd.concat([d[ordered_cols] for d in dfs], ignore_index=True)
    combined_df.drop_duplicates(inplace=True)
    print(f"\nBirleştirilmiş veri seti boyutu: {combined_df.shape}")
    print(f"Ortak özellik sayısı: {len(feature_cols)}")
    return combined_df


def split_features_target(df: pd.DataFrame, target_col: str = "Label"):
    """
    DataFrame'i özellikler (X) ve hedef etiket (y) olarak ayırır.
    """
    if target_col not in df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: '{target_col}'")

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(str).str.strip()
    return X, y