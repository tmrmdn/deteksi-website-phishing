"""Modul model untuk Deteksi Website Phishing.

Dataset: UCI Phishing Websites (dataset 327), file ARFF.
Target asli: Result = -1 (phishing) / 1 (legitimate).
Di sini dipetakan ke biner: phishing = 1, legitimate = 0.

Semua fitur sudah berkode -1/0/1 (atau 0/1), jadi tidak ada
encoding kategorikal tambahan. Pipeline dipakai supaya scaler
hanya di-fit pada data latih (tidak ada data leakage).
"""

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 30 fitur dari dataset UCI Phishing Websites
FEATURES = [
    "having_IP_Address", "URL_Length", "Shortining_Service",
    "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
    "having_Sub_Domain", "SSLfinal_State", "Domain_registeration_length",
    "Favicon", "port", "HTTPS_token", "Request_URL", "URL_of_Anchor",
    "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
    "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
    "Google_Index", "Links_pointing_to_page", "Statistical_report",
]
TARGET = "Result"

# Pemetaan target: Result -1 (phishing) -> 1, Result 1 (legitimate) -> 0
TARGET_MAP = {-1: 1, 1: 0}


def load_data(path):
    """Baca file ARFF UCI dan kembalikan DataFrame dengan kolom numerik.

    Nilai ARFF terbaca sebagai bytes (b'-1', b'1'), jadi dikonversi
    ke int. Target dipetakan: -1 (phishing) -> 1, 1 (legitimate) -> 0.
    """
    data, _meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    for col in df.columns:
        # Kolom terbaca sebagai bytes, ubah ke string lalu ke int
        df[col] = df[col].apply(
            lambda v: int(v.decode()) if isinstance(v, bytes) else int(v)
        )
    df[TARGET] = df[TARGET].map(TARGET_MAP)
    return df


def prepare_features(df):
    """Pisahkan fitur (X) dan target biner (y)."""
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


def build_pipeline(model_name):
    """Bangun Pipeline (StandardScaler + model).

    Scaler di-fit hanya pada data latih karena Pipeline di-fit
    setelah train/test split, jadi tidak ada leakage.
    """
    if model_name == "logistic_regression":
        model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        )
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def train_model(X_train, y_train, model_name):
    """Latih satu model dan kembalikan Pipeline yang sudah di-fit."""
    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model, X_test, y_test):
    """Evaluasi model: accuracy, precision, recall, F1, ROC-AUC,
    dan jumlah confusion matrix (TN, FP, FN, TP)."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def get_feature_importances(model):
    """Ambil feature importance dari Random Forest (di dalam Pipeline)."""
    rf = model.named_steps["model"]
    importances = rf.feature_importances_
    return pd.DataFrame(
        {"feature": FEATURES, "importance": importances}
    ).sort_values("importance", ascending=False).reset_index(drop=True)


def predict_new_website(model, feature_values):
    """Prediksi satu website baru.

    feature_values: dict {nama_fitur: nilai -1/0/1}.
    Fitur yang tidak diberikan diisi nilai median dataset (0).
    Mengembalikan (label, probabilitas_phishing) dengan
    label 1 = phishing, 0 = legitimate.
    """
    row = {f: feature_values.get(f, 0) for f in FEATURES}
    X_new = pd.DataFrame([row], columns=FEATURES)
    proba = float(model.predict_proba(X_new)[0, 1])
    label = int(model.predict(X_new)[0])
    return label, proba


def save_model(model, path):
    """Simpan model (Pipeline) ke file .pkl."""
    import joblib

    joblib.dump(model, path)


def load_model(path):
    """Muat model (Pipeline) dari file .pkl."""
    import joblib

    return joblib.load(path)
