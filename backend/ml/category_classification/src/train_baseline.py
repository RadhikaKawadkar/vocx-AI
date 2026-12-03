"""
Baseline Model Training: TF-IDF + Logistic Regression with Hyperparameter Comparison.

Trains and compares multiple TF-IDF + Logistic Regression variants on the
validation split (including word n-grams and word+char n-grams to handle
customer spelling mistakes), handles class imbalance with balanced class
weights, selects the best configuration by Validation Macro F1, and saves
all artifacts to artifacts/baseline/.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import (
    BASELINE_DIR,
    CATEGORIES,
    ID_TO_LABEL,
    LABEL_TO_ID,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)


def _build_pipeline(cfg: Dict[str, Any]) -> Pipeline:
    """Build a TF-IDF + LogisticRegression sklearn pipeline from config."""
    if cfg["use_char_ngrams"]:
        vectorizer = FeatureUnion([
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=cfg["word_ngram_range"],
                    max_features=cfg["max_word_features"],
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=cfg["max_char_features"],
                    sublinear_tf=True,
                    min_df=3,
                ),
            ),
        ])
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=cfg["word_ngram_range"],
            max_features=cfg["max_word_features"],
            sublinear_tf=True,
            min_df=2,
        )

    clf = LogisticRegression(
        C=cfg["C"],
        class_weight=cfg["class_weight"],
        max_iter=1500,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("features", vectorizer), ("clf", clf)])


def train_baseline(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = BASELINE_DIR,
) -> Dict[str, Any]:
    """Run hyperparameter search on validation set and save best baseline pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    X_train = train_df["clean_text"].astype(str).tolist()
    y_train = train_df["category"].astype(str).tolist()
    X_val = val_df["clean_text"].astype(str).tolist()
    y_val = val_df["category"].astype(str).tolist()

    candidates = [
        {
            "name": "word_unigram_C1_balanced",
            "word_ngram_range": (1, 1),
            "use_char_ngrams": False,
            "max_word_features": 20000,
            "max_char_features": 0,
            "C": 1.0,
            "class_weight": "balanced",
        },
        {
            "name": "word_bigram_C1_balanced",
            "word_ngram_range": (1, 2),
            "use_char_ngrams": False,
            "max_word_features": 30000,
            "max_char_features": 0,
            "C": 1.0,
            "class_weight": "balanced",
        },
        {
            "name": "word_bigram_C3_balanced",
            "word_ngram_range": (1, 2),
            "use_char_ngrams": False,
            "max_word_features": 30000,
            "max_char_features": 0,
            "C": 3.0,
            "class_weight": "balanced",
        },
        {
            "name": "word_char_union_C2_balanced",
            "word_ngram_range": (1, 2),
            "use_char_ngrams": True,
            "max_word_features": 30000,
            "max_char_features": 25000,
            "C": 2.0,
            "class_weight": "balanced",
        },
    ]

    experiment_results = []
    best_pipe = None
    best_cfg = None
    best_val_macro_f1 = -1.0

    for cfg in candidates:
        t0 = time.time()
        pipe = _build_pipeline(cfg)
        pipe.fit(X_train, y_train)
        train_time = round(time.time() - t0, 3)

        val_preds = pipe.predict(X_val)
        val_acc = round(float(accuracy_score(y_val, val_preds)), 4)
        val_macro_f1 = round(float(f1_score(y_val, val_preds, average="macro")), 4)
        val_weighted_f1 = round(float(f1_score(y_val, val_preds, average="weighted")), 4)

        row = {
            "name": cfg["name"],
            "config": cfg,
            "train_seconds": train_time,
            "val_accuracy": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_weighted_f1,
        }
        experiment_results.append(row)
        print(
            f"[Baseline] {cfg['name']}: val_acc={val_acc:.4f}, "
            f"val_macro_f1={val_macro_f1:.4f}, time={train_time:.2f}s"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_pipe = pipe
            best_cfg = cfg

    # Save best pipeline & metadata
    joblib.dump(best_pipe, output_dir / "tfidf_logreg_pipeline.joblib")

    with open(output_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {"categories": CATEGORIES, "label_to_id": LABEL_TO_ID, "id_to_label": ID_TO_LABEL},
            f,
            indent=2,
        )

    summary = {
        "model_type": "tfidf_logistic_regression",
        "random_seed": RANDOM_SEED,
        "best_experiment": best_cfg["name"],
        "best_config": best_cfg,
        "best_val_macro_f1": best_val_macro_f1,
        "all_experiments": experiment_results,
    }
    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = train_baseline()
    print("Best Baseline:", res["best_experiment"], "Val Macro F1:", res["best_val_macro_f1"])
