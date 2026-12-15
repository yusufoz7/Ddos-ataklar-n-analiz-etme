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

# Nihai canlı modelin eğitiminde kullanılacak 3 ana veri seti
TRAIN_DATASETS = {
    "CIC-IDS2017 (Friday LOIC)": "data/Friday-WorkingHours-Afternoon-DDos.csv",
    "CIC-DDoS2019 (Mendeley)": "data/mendeley_dataset.csv",
    "CIC-DDoS2019 (Syn Flood)": "data/Syn-training.csv",
}

# Nihai canlı modelin eğitimine DAHİL EDİLMEYECEK kör test veri seti
BLIND_TEST_DATASETS = {
    "CIC-DDoS2019 (UDP Flood - Kör Test)": "data/UDP-testing.csv",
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
    train_dfs = {}
    blind_dfs = {}
    report_rows = []

    # 1. AŞAMA: Nihai eğitimde yer alacak 3 veri setinin her birini kendi içinde test et
    for name, path in TRAIN_DATASETS.items():
        print(f"\n[1/4] Yükleniyor ve kendi içinde test ediliyor (Eğitim Seti): {name}")
        df_part = load_data(path, binary_ddos=True, max_samples_per_class=45000, random_state=42)
        train_dfs[name] = df_part
        report_rows.append(run_benchmark(f"Tekil: {name}", df_part))

    # 2. AŞAMA: UDP-testing setini kendi içinde 5-Fold CV ile değerlendir
    for name, path in BLIND_TEST_DATASETS.items():
        print(f"\n[2/4] Yükleniyor ve tekil CV değerlendirmesi yapılıyor (Kör Test Seti): {name}")
        df_blind = load_data(path, binary_ddos=True, max_samples_per_class=45000, random_state=42)
        blind_dfs[name] = df_blind
        report_rows.append(run_benchmark(f"Tekil: {name}", df_blind))

    # 3. AŞAMA: Doğrulama tablosu için 4 veri setinin tamamını ortak özelliklerde birleştirip test et
    print("\n[3/4] Doğrulama raporu için 4 veri setinin tamamı birleştirilip test ediliyor...")
    all_dfs = {**train_dfs, **blind_dfs}
    common_cols_all = sorted(list(set.intersection(*(set(d.columns) for d in all_dfs.values()))))
    ordered_cols_all = [c for c in common_cols_all if c != "Label"] + ["Label"]

    df_combined_all_4 = pd.concat([d[ordered_cols_all] for d in all_dfs.values()], ignore_index=True)
    df_combined_all_4.drop_duplicates(inplace=True)

    report_rows.append(run_benchmark("BİRLEŞİK HAVUZ (4 Veri Seti)", df_combined_all_4))

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(MODEL_DIR / "validation_report.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("HOCAYA SUNULACAK DOĞRULAMA TABLOSU (4 Tekil CV + 4'lü Birleşik Havuz):")
    print(report_df.to_string(index=False))
    print("=" * 80)

    # 4. AŞAMA: Canlı Streamlit arayüzü için YALNIZCA 3 ana veri setiyle eğitilmiş modeli kaydet
    print("\n[4/4] Nihai merkezi model YALNIZCA 3 eğitim veri setiyle eğitilip kaydediliyor...")
    common_cols_3 = sorted(list(set.intersection(*(set(d.columns) for d in train_dfs.values()))))
    ordered_cols_3 = [c for c in common_cols_3 if c != "Label"] + ["Label"]

    df_train_3 = pd.concat([d[ordered_cols_3] for d in train_dfs.values()], ignore_index=True)
    df_train_3.drop_duplicates(inplace=True)

    X, y = split_features_target(df_train_3, target_col="Label")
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

    print(f"\nTamamlandı! Canlı model {len(df_train_3):,} satırlık 3 veri setiyle eğitildi; UDP-testing hiç görülmedi.")