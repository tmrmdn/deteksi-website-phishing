"""Jalankan pipeline Deteksi Website Phishing.

Langkah:
1. Muat dataset ARFF UCI Phishing Websites.
2. EDA: cek missing, duplikat, keseimbangan kelas.
3. Stratified train/test split 80/20 (random_state=42).
4. Latih Logistic Regression dan Random Forest (Pipeline, scaler
   hanya di-fit pada data latih).
5. Evaluasi: accuracy, precision, recall, F1, ROC-AUC + confusion matrix.
6. Simpan results/metrics.csv, results/confusion_matrix.png,
   results/feature_importances.csv, dan models/best_model.pkl
   (model terbaik berdasarkan F1).

Cara menjalankan (dari root proyek):
    python -m src.main
    python -m src.main --input dataset/"Training Dataset.arff"
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from src.model import (FEATURES, evaluate_model, get_feature_importances,
                       load_data, prepare_features, train_model)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "dataset" / "Training Dataset.arff"


def plot_confusion_matrix(model, X_test, y_test, path, title):
    """Simpan gambar confusion matrix."""
    disp = ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["Legitimate", "Phishing"],
        cmap="Blues", values_format="d",
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Pipeline Deteksi Website Phishing")
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="Path file ARFF dataset")
    parser.add_argument("--output", default=str(ROOT / "results"),
                        help="Folder output hasil")
    parser.add_argument("--model-dir", default=str(ROOT / "models"),
                        help="Folder output model")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Muat data
    df = load_data(args.input)
    print(f"Dataset: {len(df)} baris, {len(df.columns)} kolom")
    print(f"Fitur: {len(FEATURES)} | Target: Result (1=phishing, 0=legitimate)")

    # 2. EDA
    n_missing = int(df.isna().sum().sum())
    n_dup = int(df.duplicated().sum())
    n_phishing = int((df["Result"] == 1).sum())
    n_legit = int((df["Result"] == 0).sum())
    print(f"Missing values: {n_missing}")
    print(f"Baris duplikat: {n_dup}")
    print(f"Kelas: phishing={n_phishing} ({n_phishing / len(df):.1%}), "
          f"legitimate={n_legit} ({n_legit / len(df):.1%})")

    # 3. Split stratified 80/20
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} baris | Test: {len(X_test)} baris "
          f"({int(y_test.sum())} phishing di test)")

    # 4-5. Latih dan evaluasi kedua model
    results = {}
    models = {}
    for name, label in [("logistic_regression", "Logistic Regression"),
                        ("random_forest", "Random Forest")]:
        print(f"\nMelatih {label} ...")
        model = train_model(X_train, y_train, name)
        metrics = evaluate_model(model, X_test, y_test)
        results[label] = metrics
        models[label] = model
        print(f"  accuracy={metrics['accuracy']:.4f} "
              f"precision={metrics['precision']:.4f} "
              f"recall={metrics['recall']:.4f} "
              f"F1={metrics['f1']:.4f} "
              f"ROC-AUC={metrics['roc_auc']:.4f}")
        print(f"  TN={metrics['tn']} FP={metrics['fp']} "
              f"FN={metrics['fn']} TP={metrics['tp']}")
        plot_confusion_matrix(
            model, X_test, y_test,
            output_dir / f"confusion_matrix_{name}.png",
            f"Confusion Matrix — {label}",
        )

    # 6. Simpan metrik
    metrics_df = pd.DataFrame.from_dict(results, orient="index").reset_index()
    metrics_df = metrics_df.rename(columns={"index": "model"})
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    print(f"\nMetrik disimpan: {output_dir / 'metrics.csv'}")

    # Model terbaik berdasarkan F1
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = models[best_name]
    print(f"Model terbaik (F1): {best_name}")
    joblib.dump(best_model, model_dir / "best_model.pkl")
    print(f"Model disimpan: {model_dir / 'best_model.pkl'}")

    # Feature importance (dari Random Forest)
    rf_importances = get_feature_importances(models["Random Forest"])
    rf_importances.to_csv(output_dir / "feature_importances.csv", index=False)
    print("\nTop-5 fitur terpenting (Random Forest):")
    for _, row in rf_importances.head(5).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    # Gabungkan kedua confusion matrix ke satu file utama
    plot_confusion_matrix(
        best_model, X_test, y_test,
        output_dir / "confusion_matrix.png",
        f"Confusion Matrix — {best_name} (terbaik)",
    )


if __name__ == "__main__":
    main()
