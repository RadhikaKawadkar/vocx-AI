"""
Transformer Model Training: Fine-tuning Pretrained DistilBERT (distilbert-base-uncased).

Note: Pretrained weights from `distilbert-base-uncased` are fine-tuned (NOT trained
from scratch) on our 5-category customer feedback dataset using:
- Fixed random seeds across Python, NumPy, and PyTorch
- Inverse-frequency class weights in CrossEntropyLoss computed strictly from train split
- Dynamic padding up to max_length=96
- AdamW optimizer with linear warmup and decay
- Validation evaluation after each epoch with early stopping & best checkpoint saving
"""

import json
import random
import time
from pathlib import Path
from typing import Dict, Any, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from .config import (
    CATEGORIES,
    DISTILBERT_DIR,
    ID_TO_LABEL,
    LABEL_TO_ID,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ReviewDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 96):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class LengthBucketBatchSampler(Sampler[List[int]]):
    """
    Mega-batch length-grouped sampler: groups indices into pools, sorts by token length
    within each pool to minimize padding waste on CPU, then shuffles batch order per epoch.
    """

    def __init__(self, lengths: List[int], batch_size: int, seed: int = RANDOM_SEED):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        pool_size = self.batch_size * 50
        batches: List[List[int]] = []
        for start in range(0, len(indices), pool_size):
            pool = indices[start : start + pool_size]
            pool.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            loss = loss_fn(outputs.logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(1, len(all_labels))
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    return {
        "loss": round(float(avg_loss), 4),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
    }


def train_distilbert(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = DISTILBERT_DIR,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 4e-5,
    weight_decay: float = 0.01,
    max_length: int = 64,
    patience: int = 2,
    num_threads: int = 10,
) -> Dict[str, Any]:
    """Fine-tune pretrained DistilBERT and save best checkpoint + training logs."""
    set_seed(RANDOM_SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(num_threads)
    print(f"[DistilBERT] Device={device}, num_threads={torch.get_num_threads()}", flush=True)

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    train_texts = train_df["clean_text"].astype(str).tolist()
    train_labels = train_df["label_id"].astype(int).tolist()
    val_texts = val_df["clean_text"].astype(str).tolist()
    val_labels = val_df["label_id"].astype(int).tolist()

    # Load pretrained tokenizer and model (local cache first, fallback to download if needed)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(CATEGORIES),
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
            local_files_only=True,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(CATEGORIES),
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )

    model.to(device)

    train_dataset = ReviewDataset(train_texts, train_labels, tokenizer, max_length=max_length)
    val_dataset = ReviewDataset(val_texts, val_labels, tokenizer, max_length=max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_lengths = [len(ids) for ids in train_dataset.encodings["input_ids"]]
    batch_sampler = LengthBucketBatchSampler(train_lengths, batch_size=batch_size, seed=RANDOM_SEED)
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    # Compute smoothed class weights from train split only to handle class imbalance
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CATEGORIES)),
        y=np.array(train_labels),
    )
    # Mild square-root smoothing keeps minority recall high without over-penalizing majority precision
    smoothed_weights = np.sqrt(raw_weights)
    class_weights_tensor = torch.tensor(smoothed_weights, dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.10 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    total_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        seen = 0
        ep_start = time.time()

        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad()
            outputs = model(**inputs)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            bs = labels.size(0)
            epoch_loss += loss.item() * bs
            seen += bs

            if step % 50 == 0 or step == len(train_loader):
                elapsed = time.time() - ep_start
                print(
                    f"  Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | "
                    f"train_loss={epoch_loss / seen:.4f} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

        train_loss_avg = round(float(epoch_loss / max(1, seen)), 4)
        val_metrics = _evaluate(model, val_loader, loss_fn, device)
        ep_duration = round(time.time() - ep_start, 2)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss_avg,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "epoch_seconds": ep_duration,
        }
        history.append(epoch_record)
        print(
            f"[DistilBERT] Epoch {epoch} Summary: train_loss={train_loss_avg:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} ({ep_duration:.1f}s)",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            no_improve_epochs = 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  -> Saved new best checkpoint (val_macro_f1={best_val_f1:.4f})", flush=True)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"[DistilBERT] Early stopping triggered after epoch {epoch}.", flush=True)
                break

    total_seconds = round(time.time() - total_start, 2)

    # Save label mapping & training config/history
    with open(output_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {"categories": CATEGORIES, "label_to_id": LABEL_TO_ID, "id_to_label": ID_TO_LABEL},
            f,
            indent=2,
        )

    training_config = {
        "model_type": "distilbert_fine_tuned",
        "pretrained_base_model": model_name,
        "trained_from_scratch": False,
        "num_labels": len(CATEGORIES),
        "categories": CATEGORIES,
        "random_seed": RANDOM_SEED,
        "epochs_configured": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_length": max_length,
        "early_stopping_patience": patience,
        "class_weights_smoothed": {CATEGORIES[i]: round(float(smoothed_weights[i]), 4) for i in range(len(CATEGORIES))},
        "device": str(device),
        "total_training_seconds": total_seconds,
        "history": history,
    }
    with open(output_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    # Plot training & validation loss curve
    ep_nums = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(ep_nums, [h["train_loss"] for h in history], marker="o", label="Train Loss", color="#6366f1")
    axes[0].plot(ep_nums, [h["val_loss"] for h in history], marker="s", label="Val Loss", color="#f59e0b")
    axes[0].set_title("DistilBERT Training vs Validation Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(ep_nums)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep_nums, [h["val_accuracy"] for h in history], marker="o", label="Val Accuracy", color="#10b981")
    axes[1].plot(ep_nums, [h["val_macro_f1"] for h in history], marker="s", label="Val Macro F1", color="#0ea5e9")
    axes[1].set_title("DistilBERT Validation Metrics", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(ep_nums)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png")
    plt.close(fig)

    return training_config


if __name__ == "__main__":
    cfg = train_distilbert()
    print(json.dumps(cfg, indent=2))
