"""Train the term-deposit subscription model and write xgb.pkl + metrics.json.

Usage:
    python train_model.py

Reads data_encoded.pkl (the label-encoded UCI Bank Marketing matrix, 41,188
rows x 20 columns), holds out a stratified 20% test split, fits an XGBoost
classifier on the remaining 80%, and reports test-set metrics. The fitted
model is saved as xgb.pkl for app.py; the metrics are saved as metrics.json.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data_encoded.pkl"
MODEL_PATH = BASE / "xgb.pkl"
METRICS_PATH = BASE / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def main() -> None:
    df: pd.DataFrame = joblib.load(DATA_PATH)

    # Keep X as a DataFrame so the fitted model exposes feature_names_in_,
    # which app.py uses to order the input columns.
    X = df.drop(columns="y")
    y = df["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos

    params = {
        "n_estimators": 400,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": 4,
    }

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    majority_baseline = float(max(y_test.mean(), 1 - y_test.mean()))

    booster = model.get_booster()
    gain = booster.get_score(importance_type="gain")
    top_features = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)[:10]

    metrics = {
        "dataset": {
            "rows": int(len(df)),
            "features": int(X.shape[1]),
            "positive_rate": round(float(y.mean()), 4),
        },
        "split": {
            "test_size": TEST_SIZE,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_negatives": neg,
            "train_positives": pos,
        },
        "model": {"type": "XGBClassifier", "params": params},
        "test_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "average_precision": round(float(average_precision_score(y_test, proba)), 4),
            "threshold": 0.5,
            "precision_positive": round(float(precision_score(y_test, pred)), 4),
            "recall_positive": round(float(recall_score(y_test, pred)), 4),
            "f1_positive": round(float(f1_score(y_test, pred)), 4),
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "majority_class_baseline_accuracy": round(majority_baseline, 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "top_10_feature_importance_gain": [
            {"feature": name, "gain": round(float(value), 4)} for name, value in top_features
        ],
    }

    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
