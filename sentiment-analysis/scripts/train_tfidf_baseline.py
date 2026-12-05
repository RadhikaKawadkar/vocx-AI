"""Train and evaluate a TF-IDF + LinearSVC baseline for English sentiment.

This is the first production-modeling step for the confirmed English-only architecture.
It uses the already verified Yelp splits:
- train = 584,978
- validation = 64,998
- test = 50,000

Canonical label mapping:
0 = Negative
1 = Neutral
2 = Positive
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "combined"
RUN_DIR = PROJECT_ROOT / "checkpoints" / "baseline" / "yelp_tfidf_linear_svc"
RUN_DIR.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
REQUIRED_SPLITS = {"train": 584978, "val": 64998, "test": 50000}


def load_split(split_name: str) -> pd.DataFrame:
    path = DATA_DIR / f"combined_{split_name}.csv"
    df = pd.read_csv(path, usecols=["text", "language", "sentiment"])
    en = df[df["language"] == "en"].copy()
    en["sentiment"] = pd.to_numeric(en["sentiment"], errors="coerce").astype(int)
    if len(en) != REQUIRED_SPLITS[split_name]:
        raise ValueError(
            f"Expected {REQUIRED_SPLITS[split_name]} English rows for {split_name}, found {len(en)}"
        )
    return en


def build_pipeline() -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_features=200000,
        sublinear_tf=True,
    )
    classifier = LinearSVC(
        C=1.0,
        loss="squared_hinge",
        dual="auto",
        random_state=42,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "per_class": {
            str(label): {
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
                "label_name": LABEL_NAMES[label],
            }
            for idx, label in enumerate([0, 1, 2])
        },
    }
    return metrics


def save_json(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def main() -> None:
    start = time.time()

    train_df = load_split("train")
    val_df = load_split("val")
    test_df = load_split("test")

    X_train = train_df["text"].astype(str)
    y_train = train_df["sentiment"].astype(int)
    X_val = val_df["text"].astype(str)
    y_val = val_df["sentiment"].astype(int)
    X_test = test_df["text"].astype(str)
    y_test = test_df["sentiment"].astype(int)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    val_pred = pipeline.predict(X_val)
    test_pred = pipeline.predict(X_test)

    val_metrics = compute_metrics(y_val, val_pred)
    test_metrics = compute_metrics(y_test, test_pred)

    val_cm = confusion_matrix(y_val, val_pred, labels=[0, 1, 2]).tolist()
    test_cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2]).tolist()

    config = {
        "project": "VOCX AI sentiment analysis",
        "architecture": "English-only production sentiment",
        "dataset": "Yelp Review Full",
        "dataset_split_contract": {"train": 584978, "val": 64998, "test": 50000},
        "canonical_labels": {"0": "Negative", "1": "Neutral", "2": "Positive"},
        "vectorizer": {
            "type": "TfidfVectorizer",
            "lowercase": True,
            "strip_accents": "unicode",
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_features": 200000,
            "sublinear_tf": True,
        },
        "classifier": {
            "type": "LinearSVC",
            "C": 1.0,
            "loss": "squared_hinge",
            "dual": "auto",
            "random_state": 42,
        },
        "training_time_seconds": None,
        "notes": "Chosen over Logistic Regression for strong sparse-text performance and practical large-scale TF-IDF training efficiency.",
    }

    total_time = time.time() - start
    config["training_time_seconds"] = round(total_time, 3)

    model_path = RUN_DIR / "tfidf_linear_svc_pipeline.pkl"
    with model_path.open("wb") as fh:
        pickle.dump(pipeline, fh)

    save_json(RUN_DIR / "config.json", config)
    save_json(RUN_DIR / "validation_metrics.json", {"metrics": val_metrics, "confusion_matrix": val_cm})
    save_json(RUN_DIR / "test_metrics.json", {"metrics": test_metrics, "confusion_matrix": test_cm})

    print("=== Baseline Training Complete ===")
    print(f"Model saved to: {model_path}")
    print(f"Training time: {config['training_time_seconds']} seconds")
    print("Validation metrics:")
    print(json.dumps(val_metrics, indent=2, ensure_ascii=False))
    print("Test metrics:")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    print("Validation confusion matrix:")
    print(json.dumps(val_cm, indent=2))
    print("Test confusion matrix:")
    print(json.dumps(test_cm, indent=2))


if __name__ == "__main__":
    main()
