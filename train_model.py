from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_data, split_features_target
from src.preprocessing import build_pipeline

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

DATASETS = {
    "CIC-IDS2017 (Friday LOIC)": "data/Friday-WorkingHours-Afternoon-DDos.csv",
    "CIC-DDoS2019 (Mendeley)": "data/mendeley_dataset.csv",
    "CIC-DDoS2019 (Syn Flood)": "data/Syn-training.csv",
    "CIC-DDoS2019 (UDP Flood)": "data/UDP-testing.csv",
}


def run_benchmark(name: str, df: pd.DataFrame) -> dict:
    """Veri sızıntısı olmadan %80/%20 testi ve 5-Fold Cross-Validation çalıştırır."""
    X, y = split_features_target(df, target_col="Label")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipe = build_pipeline()
    X_tr_p = pipe.fit_transform(X_tr)
    X_te_p = pipe.transform(X_te)

    clf = RandomForestClassifier(
        n_estimators=150, max_depth=24, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    clf.fit(X_tr_p, y_tr)
    y_pred = clf.predict(X_te_p)

    # Her fold içinde ön işleme yalnızca eğitim parçasına uygulanır (Sıfır Data Leakage)
    cv_pipeline = Pipeline(
        [
            ("prep", build_pipeline()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=24,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_res = cross_validate(
        cv_pipeline,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "f1_macro"],
        n_jobs=-1,
    )

    return {
        "Veri Seti / Kapsam": name,
        "Örnek Sayısı": len(df),
        "Test Accuracy (%)": round(accuracy_score(y_te, y_pred) * 100, 2),
        "Precision (%)": round(precision_score(y_te, y_pred, pos_label="DDoS") * 100, 2),
        "Recall (%)": round(recall_score(y_te, y_pred, pos_label="DDoS") * 100, 2),
        "F1-Score (%)": round(f1_score(y_te, y_pred, pos_label="DDoS") * 100, 2),
        "5-Fold CV Accuracy (%)": f"{cv_res['test_accuracy'].mean() * 100:.2f} ± {cv_res['test_accuracy'].std() * 100:.2f}",
        "5-Fold CV F1 (%)": round(cv_res["test_f1_macro"].mean() * 100, 2),
    }


if __name__ == "__main__":
    loaded_dfs = {}
    report_rows = []

    # 1. AŞAMA: 4 veri setinin her birini kendi içinde (Tekil + 5-Fold CV) test et
    for name, path in DATASETS.items():
        print(f"\n[1/3] Yükleniyor ve kendi içinde test ediliyor: {name}")
        df_part = load_data(path, binary_ddos=True, max_samples_per_class=45000, random_state=42)
        loaded_dfs[name] = df_part
        report_rows.append(run_benchmark(f"Tekil: {name}", df_part))

    # 2. AŞAMA: 4 veri setini ortak özelliklerde birleştirip genel testi çalıştır
    print("\n[2/3] 4 veri seti birleştiriliyor ve genel doğrulama yapılıyor...")
    common_cols = sorted(list(set.intersection(*(set(d.columns) for d in loaded_dfs.values()))))
    feature_cols = [c for c in common_cols if c != "Label"]
    ordered_cols = feature_cols + ["Label"]

    df_combined = pd.concat([d[ordered_cols] for d in loaded_dfs.values()], ignore_index=True)
    df_combined.drop_duplicates(inplace=True)

    report_rows.append(run_benchmark("BİRLEŞİK HAVUZ (4 Veri Seti)", df_combined))

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(MODEL_DIR / "validation_report.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("HOCAYA SUNULACAK 4 VERİ SETLİ NİHAİ DOĞRULAMA TABLOSU:")
    print(report_df.to_string(index=False))
    print("=" * 80)

    # 3. AŞAMA: Canlı Streamlit arayüzü için nihai 4-veri-setli merkezi modeli eğit ve kaydet
    print("\n[3/3] Nihai 4-veri-setli merkezi model kaydediliyor...")
    X, y = split_features_target(df_combined, target_col="Label")
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    X_train_prepared = pipeline.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=150, max_depth=24, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    model.fit(X_train_prepared, y_train)

    joblib.dump(pipeline, MODEL_DIR / "preprocessing_pipeline_local.pkl")
    joblib.dump(model, MODEL_DIR / "random_forest_local.pkl")
    joblib.dump(feature_columns, MODEL_DIR / "feature_columns_local.pkl")

    print("\nTamamlandı! Modeller ve validation_report.csv (4 veri seti) güncellendi.")