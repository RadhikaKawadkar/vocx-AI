"""Short RoBERTa timing experiment on verified English Yelp data.

This is intentionally a short subset timing run for hardware profiling, not the
final production training run. It trains on a stratified subset of the verified
English train split and evaluates on the existing validation set.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast, get_linear_schedule_with_warmup


SEED = 42
MAX_LENGTH = 128
SUBSET_SIZE = 15000
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
NUM_EPOCHS = 1
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "roberta_timing" / "subset_15000"

LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_verified_english_splits() -> Dict[str, pd.DataFrame]:
    proc_dir = Path(__file__).resolve().parent.parent / "data" / "processed" / "combined"
    splits = {}
    for split_name in ["train", "val", "test"]:
        df = pd.read_csv(proc_dir / f"combined_{split_name}.csv", usecols=["text", "language", "sentiment"])
        en = df[df["language"] == "en"].copy()
        en["sentiment"] = pd.to_numeric(en["sentiment"], errors="coerce").astype(int)
        splits[split_name] = en
    expected = {"train": 584978, "val": 64998, "test": 50000}
    for split_name, expected_rows in expected.items():
        if len(splits[split_name]) != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows in {split_name}, found {len(splits[split_name])}")
    return splits


def stratified_subset(train_df: pd.DataFrame, n_total: int = SUBSET_SIZE, seed: int = SEED) -> pd.DataFrame:
    n_per_class = n_total // 3
    parts = []
    for label in [0, 1, 2]:
        class_df = train_df[train_df["sentiment"] == label].copy()
        sample_n = min(len(class_df), n_per_class)
        sample = class_df.sample(n=sample_n, random_state=seed + label, replace=False)
        parts.append(sample)
    subset = pd.concat(parts, ignore_index=True)
    subset = subset.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return subset


class SentimentDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer: RobertaTokenizerFast, max_length: int) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0)),
        "per_class": {}
    }
    for idx, label in enumerate([0, 1, 2]):
        metrics["per_class"][str(label)] = {
            "label_name": LABEL_NAMES[label],
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }
    return metrics


def evaluate_model(model: RobertaForSequenceClassification, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item() * labels.size(0)
            total_examples += labels.size(0)
            logits = outputs.logits
            preds = logits.argmax(dim=-1)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
    avg_loss = total_loss / max(total_examples, 1)
    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = float(avg_loss)
    metrics["confusion_matrix"] = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2]).tolist()
    return metrics


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_verified_english_splits()
    train_df = splits["train"]
    val_df = splits["val"]
    subset = stratified_subset(train_df, n_total=SUBSET_SIZE, seed=SEED)

    tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
    train_texts = subset["text"].astype(str).tolist()
    train_labels = subset["sentiment"].astype(int).tolist()
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["sentiment"].astype(int).tolist()

    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=3)
    model.to(device)

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    num_training_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

    model.train()
    training_start = time.time()
    total_loss = 0.0
    total_tokens = 0
    global_step = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / GRAD_ACCUM_STEPS
                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            total_loss += loss.item() * GRAD_ACCUM_STEPS
            total_tokens += labels.size(0)

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

    elapsed = time.time() - training_start
    steps_per_sec = global_step / max(elapsed, 1e-8)
    training_loss = total_loss / max(global_step, 1)

    val_metrics = evaluate_model(model, val_loader, device)
    final_metrics = {
        "subset_size": len(subset),
        "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRAD_ACCUM_STEPS,
        "max_length": MAX_LENGTH,
        "num_epochs": NUM_EPOCHS,
        "num_training_steps": global_step,
        "steps_per_sec": float(steps_per_sec),
        "elapsed_training_time_seconds": float(elapsed),
        "training_loss": float(training_loss),
        "validation_loss": float(val_metrics["loss"]),
        "validation_accuracy": float(val_metrics["accuracy"]),
        "validation_macro_f1": float(val_metrics["macro_f1"]),
        "validation_weighted_f1": float(val_metrics["weighted_f1"]),
        "validation_per_class": val_metrics["per_class"],
        "validation_confusion_matrix": val_metrics["confusion_matrix"],
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_total_memory_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)) if torch.cuda.is_available() else None,
        "gpu_reserved_memory_mb": round(torch.cuda.memory_reserved(0) / (1024 ** 2)) if torch.cuda.is_available() else None,
        "gpu_max_allocated_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2)) if torch.cuda.is_available() else None,
        "seed": SEED,
        "model_name": "roberta-base",
        "arch": "RoBERTa-base sentence classification",
        "task": "3-class English sentiment classification",
        "labels": {"0": "Negative", "1": "Neutral", "2": "Positive"},
    }

    with (OUTPUT_DIR / "timing_run_config.json").open("w", encoding="utf-8") as fh:
        json.dump(final_metrics, fh, ensure_ascii=False, indent=2)

    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
