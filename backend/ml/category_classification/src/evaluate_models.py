"""
Comprehensive Model Evaluation & Comparison Script for VOCX AI Category Classification.

Evaluates both the Baseline (TF-IDF + Logistic Regression) and Transformer
(Fine-tuned DistilBERT) models on the independent held-out test set, plus an
unseen real-world customer review generalization suite. Computes all required
metrics, confusion matrices, error-pair breakdowns (Payment/Refund, Technical/Login,
Delivery/Refund), latency benchmarks, and exports the winning model to artifacts/final/.
"""

import json
import shutil
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import (
    ARTIFACTS_DIR,
    BASELINE_DIR,
    CATEGORIES,
    DISTILBERT_DIR,
    FINAL_MODEL_DIR,
    PROCESSED_DATA_DIR,
)
from .preprocessing import preprocess_text


UNSEEN_REAL_WORLD_REVIEWS: List[Tuple[str, str]] = [
    ("I was charged twice for my order.", "Payment"),
    ("My package has not arrived yet.", "Delivery"),
    ("I requested a refund but haven't received my money.", "Refund"),
    ("The application keeps crashing whenever I open it.", "Technical"),
    ("I am unable to log into my account.", "Login"),
    ("UPI payment failed and money was deducted from my bank account.", "Payment"),
    ("Credit card transaction declined even though my balance is sufficient.", "Payment"),
    ("Courier lost my parcel and tracking has been stuck for four days.", "Delivery"),
    ("Received a damaged product with a missing item inside the box.", "Delivery"),
    ("Returned the defective item last week, still waiting for reimbursement.", "Refund"),
    ("How long does it take for my refund to show up in my wallet?", "Refund"),
    ("Screen freezes on the checkout page and the app keeps force closing.", "Technical"),
    ("After the latest update the mobile app throws an unexpected error on startup.", "Technical"),
    ("OTP is not coming and I am locked out when trying to sign in.", "Login"),
    ("Forgot my password and cannot reset it to access my profile.", "Login"),
    # Spelling mistakes & informal punctuation
    ("packge nt delivred yet!! very late shippng", "Delivery"),
    ("appliaction crashs evry time i opn it!!!", "Technical"),
    ("unabel to logn into my acount, passwrd reset failng", "Login"),
    ("dobule chargd on my visa crd at chekout!", "Payment"),
    ("still waitng fr my refnd money back pls!!", "Refund"),
]


def _compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] = CATEGORIES,
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_category = {
        cat: {
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1_score": round(float(per_f1[i]), 4),
            "support": int(per_sup[i]),
        }
        for i, cat in enumerate(labels)
    }

    # Specific confusion pair tracking
    idx_map = {c: i for i, c in enumerate(labels)}
    pair_errors = {}
    for a, b in [("Payment", "Refund"), ("Technical", "Login"), ("Delivery", "Refund")]:
        ia, ib = idx_map[a], idx_map[b]
        pair_errors[f"{a}_vs_{b}"] = {
            f"{a}_predicted_as_{b}": int(cm[ia, ib]),
            f"{b}_predicted_as_{a}": int(cm[ib, ia]),
            "total_pair_confusions": int(cm[ia, ib] + cm[ib, ia]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_category": per_category,
        "confusion_matrix": cm.tolist(),
        "confusion_pair_analysis": pair_errors,
        "classification_report_text": classification_report(
            y_true, y_pred, labels=labels, digits=4, zero_division=0
        ),
    }


def _plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(CATEGORIES)),
        yticks=np.arange(len(CATEGORIES)),
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES,
        title=title,
        ylabel="True Category",
        xlabel="Predicted Category",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _predict_baseline(pipe, texts: List[str]) -> Tuple[List[str], List[float], float]:
    cleaned = [preprocess_text(t) for t in texts]
    t0 = time.time()
    preds = pipe.predict(cleaned).tolist()
    probs = pipe.predict_proba(cleaned).max(axis=1).tolist()
    ms_per_sample = ((time.time() - t0) / max(1, len(texts))) * 1000.0
    return preds, probs, round(ms_per_sample, 3)


def _predict_distilbert(
    model,
    tokenizer,
    texts: List[str],
    batch_size: int = 64,
    max_length: int = 96,
) -> Tuple[List[str], List[float], float]:
    cleaned = [preprocess_text(t) for t in texts]
    model.eval()
    device = next(model.parameters()).device
    preds: List[str] = []
    confs: List[float] = []

    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(cleaned), batch_size):
            batch_texts = cleaned[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)
            for pid, p in zip(pred_ids.cpu().tolist(), max_probs.cpu().tolist()):
                preds.append(model.config.id2label[pid])
                confs.append(float(p))
    ms_per_sample = ((time.time() - t0) / max(1, len(texts))) * 1000.0
    return preds, confs, round(ms_per_sample, 3)


def evaluate_all(
    processed_dir: Path = PROCESSED_DATA_DIR,
    baseline_dir: Path = BASELINE_DIR,
    distilbert_dir: Path = DISTILBERT_DIR,
    final_dir: Path = FINAL_MODEL_DIR,
    comparison_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Evaluate baseline and DistilBERT models, compare, and export winner to final/."""
    test_df = pd.read_csv(processed_dir / "test.csv")
    test_texts = test_df["raw_text"].astype(str).tolist()
    y_test = test_df["category"].astype(str).tolist()

    unseen_texts = [t for t, _ in UNSEEN_REAL_WORLD_REVIEWS]
    unseen_labels = [lbl for _, lbl in UNSEEN_REAL_WORLD_REVIEWS]

    results: Dict[str, Any] = {"test_set_size": len(y_test), "unseen_suite_size": len(unseen_labels), "models": {}}

    # 1. Baseline Evaluation
    baseline_pipe = joblib.load(baseline_dir / "tfidf_logreg_pipeline.joblib")
    b_preds, _, b_ms = _predict_baseline(baseline_pipe, test_texts)
    b_metrics = _compute_metrics(y_test, b_preds)
    b_metrics["avg_inference_ms_per_sample"] = b_ms
    _plot_confusion_matrix(
        np.array(b_metrics["confusion_matrix"]),
        "Baseline (TF-IDF + LogReg) Confusion Matrix",
        baseline_dir / "confusion_matrix.png",
    )

    bu_preds, bu_confs, _ = _predict_baseline(baseline_pipe, unseen_texts)
    bu_acc = round(float(accuracy_score(unseen_labels, bu_preds)), 4)
    b_metrics["unseen_generalization_accuracy"] = bu_acc
    b_metrics["unseen_predictions"] = [
        {
            "text": txt,
            "expected": exp,
            "predicted": pred,
            "confidence": round(float(conf), 4),
            "correct": pred == exp,
        }
        for txt, exp, pred, conf in zip(unseen_texts, unseen_labels, bu_preds, bu_confs)
    ]
    with open(baseline_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(b_metrics, f, indent=2)
    results["models"]["tfidf_logistic_regression"] = b_metrics

    # 2. DistilBERT Evaluation (only when both config.json and model.safetensors exist)
    distilbert_available = (
        (distilbert_dir / "config.json").exists()
        and (distilbert_dir / "model.safetensors").exists()
    )
    if not distilbert_available:
        print(
            f"[Evaluation] Skipping DistilBERT evaluation: required artifacts "
            f"(config.json and model.safetensors) not found in {distilbert_dir}."
        )
    if distilbert_available:
        torch.set_num_threads(10)
        tok = AutoTokenizer.from_pretrained(distilbert_dir, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(distilbert_dir, local_files_only=True)
        d_preds, _, d_ms = _predict_distilbert(mdl, tok, test_texts)
        d_metrics = _compute_metrics(y_test, d_preds)
        d_metrics["avg_inference_ms_per_sample"] = d_ms
        _plot_confusion_matrix(
            np.array(d_metrics["confusion_matrix"]),
            "Fine-Tuned DistilBERT Confusion Matrix",
            distilbert_dir / "confusion_matrix.png",
        )

        du_preds, du_confs, _ = _predict_distilbert(mdl, tok, unseen_texts)
        du_acc = round(float(accuracy_score(unseen_labels, du_preds)), 4)
        d_metrics["unseen_generalization_accuracy"] = du_acc
        d_metrics["unseen_predictions"] = [
            {
                "text": txt,
                "expected": exp,
                "predicted": pred,
                "confidence": round(float(conf), 4),
                "correct": pred == exp,
            }
            for txt, exp, pred, conf in zip(unseen_texts, unseen_labels, du_preds, du_confs)
        ]
        with open(distilbert_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(d_metrics, f, indent=2)
        results["models"]["distilbert_fine_tuned"] = d_metrics

    # 3. Evidence-based Final Model Selection
    # Prefer DistilBERT if it achieves >= baseline Macro F1 OR substantially higher unseen generalization
    if distilbert_available:
        d_f1 = d_metrics["macro_f1"]
        b_f1 = b_metrics["macro_f1"]
        if (d_f1 >= b_f1 - 0.005 and du_acc >= bu_acc) or (du_acc > bu_acc + 0.05 and d_f1 >= 0.95):
            selected_key = "distilbert_fine_tuned"
            selected_src = distilbert_dir
            justification = (
                f"Selected Fine-Tuned DistilBERT (test Macro F1={d_f1:.4f}, accuracy={d_metrics['accuracy']:.4f}, "
                f"unseen real-world accuracy={du_acc:.4f} vs baseline Macro F1={b_f1:.4f}, "
                f"unseen accuracy={bu_acc:.4f}). DistilBERT provides superior semantic generalization on "
                f"unseen customer phrasings and typos while maintaining fast CPU inference ({d_ms:.1f} ms/review)."
            )
        else:
            selected_key = "tfidf_logistic_regression"
            selected_src = baseline_dir
            justification = (
                f"Selected TF-IDF + Logistic Regression (test Macro F1={b_f1:.4f}, unseen accuracy={bu_acc:.4f}, "
                f"latency={b_ms:.2f} ms/review) over DistilBERT (test Macro F1={d_f1:.4f}, unseen accuracy={du_acc:.4f}) "
                f"based on superior or equivalent empirical performance and lower computational footprint."
            )
    else:
        selected_key = "tfidf_logistic_regression"
        selected_src = baseline_dir
        justification = "DistilBERT checkpoint not present; selected TF-IDF + Logistic Regression baseline."

    # Export winning model artifacts to artifacts/final/
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(selected_src, final_dir)

    final_meta = {
        "selected_model": selected_key,
        "categories": CATEGORIES,
        "selection_justification": justification,
        "model_metrics": results["models"][selected_key],
    }
    with open(final_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(final_meta, f, indent=2)

    # Model Comparison Chart & Summary
    comparison_rows = []
    for name, m in results["models"].items():
        comparison_rows.append(
            {
                "model": name,
                "test_accuracy": m["accuracy"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "unseen_accuracy": m["unseen_generalization_accuracy"],
                "latency_ms_per_sample": m["avg_inference_ms_per_sample"],
            }
        )
    results["selected_model"] = selected_key
    results["selection_justification"] = justification
    results["comparison_table"] = comparison_rows

    comparison_dir.mkdir(parents=True, exist_ok=True)
    with open(comparison_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    if len(comparison_rows) > 1:
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        metric_keys = ["test_accuracy", "macro_f1", "weighted_f1", "unseen_accuracy"]
        metric_labels = ["Test Accuracy", "Test Macro F1", "Test Weighted F1", "Unseen Review Acc"]
        x = np.arange(len(metric_keys))
        width = 0.34
        b_vals = [results["models"]["tfidf_logistic_regression"][k if k != "test_accuracy" and k != "unseen_accuracy" else ("accuracy" if k == "test_accuracy" else "unseen_generalization_accuracy")] for k in metric_keys]
        d_vals = [results["models"]["distilbert_fine_tuned"][k if k != "test_accuracy" and k != "unseen_accuracy" else ("accuracy" if k == "test_accuracy" else "unseen_generalization_accuracy")] for k in metric_keys]

        ax.bar(x - width / 2, b_vals, width, label="TF-IDF + LogReg", color="#64748b")
        ax.bar(x + width / 2, d_vals, width, label="Fine-Tuned DistilBERT", color="#6366f1")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0.5, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Baseline vs DistilBERT Performance Comparison", fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(comparison_dir / "model_comparison.png")
        plt.close(fig)

    return results


if __name__ == "__main__":
    summary = evaluate_all()
    print(json.dumps(summary["comparison_table"], indent=2))
    print("Selected:", summary["selected_model"])
    print("Justification:", summary["selection_justification"])
