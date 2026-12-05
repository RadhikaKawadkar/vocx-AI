"""Train and evaluate the final one-epoch English Yelp RoBERTa model."""

from __future__ import annotations

import gc
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    RobertaForSequenceClassification,
    RobertaTokenizerFast,
    get_linear_schedule_with_warmup,
)


SEED = 42
MODEL_NAME = "roberta-base"
MAX_LENGTH = 128
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
NUM_EPOCHS = 1
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
GRADIENT_CLIP_NORM = 1.0
LOG_EVERY_STEPS = 500
EXPECTED_COUNTS = {"train": 584978, "val": 64998, "test": 50000}
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "combined"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "roberta"
BASELINE_DIR = (
    PROJECT_ROOT / "checkpoints" / "baseline" / "yelp_tfidf_linear_svc"
)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file_handle:
        json.dump(value, file_handle, ensure_ascii=False, indent=2)
        file_handle.write("\n")
    temporary_path.replace(path)


def load_english_split(split_name: str) -> pd.DataFrame:
    data_path = DATA_DIR / f"combined_{split_name}.csv"
    dataframe = pd.read_csv(
        data_path,
        usecols=["text", "language", "sentiment"],
    )
    english = dataframe.loc[
        dataframe["language"] == "en", ["text", "sentiment"]
    ].copy()
    english["sentiment"] = pd.to_numeric(english["sentiment"], errors="coerce")

    expected_rows = EXPECTED_COUNTS[split_name]
    if len(english) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} English rows in {split_name}, "
            f"found {len(english)}"
        )
    if english["text"].isna().any() or english["sentiment"].isna().any():
        raise ValueError(
            f"Found missing text or sentiment values in {split_name}"
        )

    english["sentiment"] = english["sentiment"].astype(int)
    found_labels = set(english["sentiment"].unique())
    if found_labels != set(LABEL_NAMES):
        raise ValueError(
            f"Unexpected labels in {split_name}: {sorted(found_labels)}"
        )
    return english.reset_index(drop=True)


class SentimentDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: RobertaTokenizerFast,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    precision, recall, class_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    per_class = {}
    for index, label in enumerate([0, 1, 2]):
        per_class[str(label)] = {
            "label_name": LABEL_NAMES[label],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(class_f1[index]),
            "support": int(support[index]),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=[0, 1, 2],
                average="weighted",
                zero_division=0,
            )
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1, 2]
        ).tolist(),
    }


def evaluate_model(
    model: RobertaForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
    split_name: str,
) -> dict[str, Any]:
    model.eval()
    all_labels: list[int] = []
    all_predictions: list[int] = []
    loss_total = 0.0
    example_total = 0

    with torch.inference_mode():
        for batch in tqdm(
            loader,
            desc=f"Evaluating {split_name}",
            unit="batch",
        ):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(
                device, non_blocking=True
            )
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            loss_total += outputs.loss.float().item() * labels.size(0)
            example_total += labels.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(
                outputs.logits.argmax(dim=-1).cpu().tolist()
            )

    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = float(loss_total / example_total)
    metrics["examples"] = example_total
    return metrics


def load_baseline_metrics() -> dict[str, dict[str, float]]:
    baseline_metrics = {}
    filenames = {"val": "validation_metrics.json", "test": "test_metrics.json"}
    for split_name in ("val", "test"):
        metric_path = BASELINE_DIR / filenames[split_name]
        with metric_path.open("r", encoding="utf-8") as file_handle:
            metric_data = json.load(file_handle)
        baseline_metrics[split_name] = metric_data["metrics"]
    return baseline_metrics


def compare_baseline(
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    baseline_metrics: dict[str, dict[str, float]],
) -> dict[str, Any]:
    comparison = {}
    model_metrics = {"val": validation_metrics, "test": test_metrics}
    for split_name, current_metrics in model_metrics.items():
        comparison[split_name] = {}
        for metric_name in ("accuracy", "macro_f1", "weighted_f1"):
            baseline_value = float(baseline_metrics[split_name][metric_name])
            roberta_value = float(current_metrics[metric_name])
            comparison[split_name][metric_name] = {
                "tfidf_linear_svc": baseline_value,
                "roberta_base": roberta_value,
                "roberta_minus_tfidf": roberta_value - baseline_value,
            }
    return comparison


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; refusing to start final training on CPU"
        )

    set_seed(SEED)
    device = torch.device("cuda")
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        CHECKPOINT_ROOT / f"yelp_english_roberta_base_1epoch_{run_timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    model_dir = output_dir / "model"

    training_config = {
        "status": "running",
        "model_name": MODEL_NAME,
        "train_examples_expected": EXPECTED_COUNTS["train"],
        "validation_examples_expected": EXPECTED_COUNTS["val"],
        "test_examples_expected": EXPECTED_COUNTS["test"],
        "labels": {str(label): name for label, name in LABEL_NAMES.items()},
        "epochs": NUM_EPOCHS,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "mixed_precision": "fp16",
        "seed": SEED,
        "training_split": str(DATA_DIR / "combined_train.csv"),
        "validation_split": str(DATA_DIR / "combined_val.csv"),
        "test_split": str(DATA_DIR / "combined_test.csv"),
        "test_loaded_after_training": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "output_dir": str(output_dir),
    }
    save_json(output_dir / "training_config.json", training_config)

    train_frame = load_english_split("train")
    validation_frame = load_english_split("val")
    train_texts = train_frame["text"].astype(str).tolist()
    train_labels = train_frame["sentiment"].astype(int).tolist()
    validation_texts = validation_frame["text"].astype(str).tolist()
    validation_labels = validation_frame["sentiment"].astype(int).tolist()
    del train_frame, validation_frame
    gc.collect()

    tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_NAME)
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    validation_dataset = SentimentDataset(
        validation_texts,
        validation_labels,
        tokenizer,
    )
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True,
    )

    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
    )
    model.config.id2label = LABEL_NAMES
    model.config.label2id = {
        name: label for label, name in LABEL_NAMES.items()
    }
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=optimizer_steps,
    )
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_start = time.perf_counter()
    training_loss_sum = 0.0
    training_examples = 0
    interval_loss_sum = 0.0
    interval_examples = 0
    global_step = 0
    log_path = output_dir / "training_log.jsonl"

    with log_path.open("w", encoding="utf-8") as log_file:
        progress = tqdm(train_loader, desc="Training epoch 1/1", unit="batch")
        for batch_index, batch in enumerate(progress):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(
                device, non_blocking=True
            )
            labels = batch["labels"].to(device, non_blocking=True)
            current_window_start = (
                batch_index // GRAD_ACCUM_STEPS
            ) * GRAD_ACCUM_STEPS
            current_window_size = min(
                GRAD_ACCUM_STEPS,
                len(train_loader) - current_window_start,
            )

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            scaler.scale(loss / current_window_size).backward()
            batch_loss = float(loss.detach().float().item())
            batch_examples = labels.size(0)
            training_loss_sum += batch_loss * batch_examples
            training_examples += batch_examples
            interval_loss_sum += batch_loss * batch_examples
            interval_examples += batch_examples

            update_now = (
                (batch_index + 1) % GRAD_ACCUM_STEPS == 0
                or batch_index + 1 == len(train_loader)
            )
            if update_now:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=GRADIENT_CLIP_NORM,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                progress.set_postfix(
                    loss=f"{batch_loss:.4f}",
                    step=global_step,
                )

                if (
                    global_step % LOG_EVERY_STEPS == 0
                    or global_step == optimizer_steps
                ):
                    elapsed = time.perf_counter() - training_start
                    log_entry = {
                        "epoch": 1,
                        "global_step": global_step,
                        "training_loss": interval_loss_sum
                        / max(interval_examples, 1),
                        "elapsed_training_time_seconds": elapsed,
                        "steps_per_second": global_step / max(elapsed, 1e-9),
                    }
                    log_file.write(json.dumps(log_entry) + "\n")
                    log_file.flush()
                    interval_loss_sum = 0.0
                    interval_examples = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_training_seconds = time.perf_counter() - training_start
    steps_per_second = global_step / max(elapsed_training_seconds, 1e-9)
    training_loss = training_loss_sum / training_examples

    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    del train_loader, train_dataset, train_texts, train_labels
    gc.collect()

    training_metrics = {
        "training_examples": EXPECTED_COUNTS["train"],
        "epochs_completed": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "optimizer_steps": global_step,
        "training_loss": float(training_loss),
        "steps_per_second": float(steps_per_second),
        "elapsed_training_time_seconds": float(elapsed_training_seconds),
    }
    save_json(output_dir / "training_metrics.json", training_metrics)

    validation_metrics = evaluate_model(
        model,
        validation_loader,
        device,
        "validation",
    )
    save_json(output_dir / "validation_metrics.json", validation_metrics)
    del (
        validation_loader,
        validation_dataset,
        validation_texts,
        validation_labels,
    )
    gc.collect()

    test_frame = load_english_split("test")
    test_texts = test_frame["text"].astype(str).tolist()
    test_labels = test_frame["sentiment"].astype(int).tolist()
    del test_frame
    gc.collect()
    test_dataset = SentimentDataset(test_texts, test_labels, tokenizer)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True,
    )
    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        "test",
    )
    save_json(output_dir / "test_metrics.json", test_metrics)

    baseline_metrics = load_baseline_metrics()
    comparison = compare_baseline(
        validation_metrics,
        test_metrics,
        baseline_metrics,
    )
    save_json(output_dir / "baseline_comparison.json", comparison)

    final_gpu_metrics = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_memory_mb": round(
            torch.cuda.get_device_properties(0).total_memory / (1024**2)
        ),
        "gpu_peak_allocated_memory_mb": round(
            torch.cuda.max_memory_allocated(device) / (1024**2)
        ),
        "gpu_peak_reserved_memory_mb": round(
            torch.cuda.max_memory_reserved(device) / (1024**2)
        ),
    }
    final_results = {
        "status": "completed",
        "model_name": MODEL_NAME,
        "training": training_metrics,
        "gpu": final_gpu_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "baseline_comparison": comparison,
        "model_checkpoint": str(model_dir),
    }
    save_json(output_dir / "final_results.json", final_results)
    training_config["status"] = "completed"
    training_config["completed_at"] = datetime.now().isoformat(
        timespec="seconds"
    )
    save_json(output_dir / "training_config.json", training_config)
    print(json.dumps(final_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
