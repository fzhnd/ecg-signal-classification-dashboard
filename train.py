"""Evaluasi per pasien (5-fold): python train.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent


def fit(X, y):
    model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, random_state=42)
    return model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def evaluate():
    df = pd.read_csv(HERE / "features.csv")
    enc = LabelEncoder()
    y = enc.fit_transform(df.label)
    X = df.drop(columns=["record", "patient", "label", "segment"])
    proba = np.zeros((len(df), 3))
    demo_model, demo_records = None, None
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, df.patient)
    for i, (tr, te) in enumerate(folds):
        model = fit(X.iloc[tr], y[tr])
        proba[te] = model.predict_proba(X.iloc[te])
        if i == 0:  # model dashboard: pasien di fold ini tidak pernah dilatih
            demo_model, demo_records = model, sorted(df.record.iloc[te].unique())
    pred = proba.argmax(1)
    per_record = pd.DataFrame(proba).groupby(df.record).mean().to_numpy().argmax(1)
    record_y = y[~df.record.duplicated()]
    return {
        "model": demo_model, "columns": list(X.columns), "classes": list(enc.classes_),
        "demo_records": demo_records,
        "labels": df.drop_duplicates("record").set_index("record")[["label", "patient"]],
        "segment_accuracy": accuracy_score(y, pred), "segment_confusion": confusion_matrix(y, pred),
        "record_accuracy": accuracy_score(record_y, per_record),
        "record_confusion": confusion_matrix(record_y, per_record),
        "importance": pd.Series(demo_model.feature_importances_, index=X.columns).nlargest(15).sort_values(),
    }


if __name__ == "__main__":
    r = evaluate()
    print(r["classes"])
    for level in ("segment", "record"):
        cm = r[f"{level}_confusion"]
        print(level, f"{r[level + '_accuracy']:.3f}", cm.tolist())
        print("recall", (np.diag(cm) / cm.sum(1)).round(3).tolist(),
              "precision", (np.diag(cm) / cm.sum(0)).round(3).tolist())
    print(r["importance"].iloc[::-1].head(6))
