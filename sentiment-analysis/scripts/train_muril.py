"""
train_muril.py - MuRIL Fine-Tuning Pipeline for Multilingual Sentiment Analysis

Part of Member 4 - Sentiment Analysis (Project VOCX AI).

LOCKED DECISIONS IMPLEMENTED HERE:
  - Model:       google/muril-base-cased  (DECISION: Primary)
  - max_length:  128 tokens               (DECISION: Token-length analysis)
  - Sampling:    alpha=0.5 language sampler (DECISION-003)
  - Class Wts:   Normalized sqrt-smoothed inverse-frequency, per-language (DECISION-004)
  - Labels:      0 = Negative, 1 = Neutral, 2 = Positive

USAGE:
  # Smoke test (2 batches / epoch, 1 epoch, tiny data sample)
  python scripts/train_muril.py --smoke-test

  # Full training
  python scripts/train_muril.py

  # With explicit hyperparameters
  python scripts/train_muril.py --epochs 5 --batch-size 32 --lr 2e-5 --max-length 128

  # Ablation with IndicBERTv2
  python scripts/train_muril.py --model-name ai4bharat/IndicBERTv2-MLM-only --run-name indicbert_ablation

OUTPUTS:
  checkpoints/muril/<run_name>/
    best_model/         <- Best checkpoint (by macro-F1 on val)
    last_model/         <- Checkpoint after final epoch
    training_log.jsonl  <- Per-step/epoch metrics (JSON Lines)
    config.json         <- Full run configuration for reproducibility
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---- Third-party (fail loudly if missing) ------------------------------------
try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    import pandas as pd
except ImportError as exc:
    print(
        f"\n[ERROR] Missing required package: {exc}\n"
        "Install with:\n"
        "  pip install torch transformers scikit-learn pandas\n"
    )
    sys.exit(1)

# ---- Project scripts on sys.path --------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from class_weight_calculator import calculate_class_weights
from language_sampler import MultilingualLanguageSampler

# ---- Logging -----------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---- Constants ---------------------------------------------------------------
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "combined")
TRAIN_CSV = os.path.join(PROCESSED_DIR, "combined_train.csv")
VAL_CSV = os.path.join(PROCESSED_DIR, "combined_val.csv")
CHECKPOINT_BASE = os.path.join(PROJECT_ROOT, "checkpoints", "muril")

LANGUAGE_CODES = ["en", "hi", "mr", "bn", "te", "ta"]
LABEL_NAMES = ["Negative", "Neutral", "Positive"]
NUM_LABELS = 3

REQUIRED_COLUMNS = {"text", "language", "sentiment"}

DEFAULT_MODEL = "google/muril-base-cased"
DEFAULT_MAX_LENGTH = 128
DEFAULT_ALPHA = 0.5
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 2e-5
DEFAULT_WARMUP_RATIO = 0.06
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_MAX_GRAD_NORM = 1.0


# =============================================================================
# 1. REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int) -> None:
    """Set all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Global random seed set to {seed}")


# =============================================================================
# 2. DATA LOADING
# =============================================================================

def load_split(
    csv_path: str,
    split_name: str,
    smoke_test: bool = False,
    pilot_fraction: Optional[float] = None,
    seed: int = DEFAULT_SEED,
) -> "pd.DataFrame":
    """
    Load a processed CSV split and validate its schema.

    Args:
        csv_path:   Absolute path to the combined CSV file.
        split_name: Human-readable name for logging (e.g. 'train', 'val').
        smoke_test: If True, sample 1% of rows (min 200, max 5000) per language.

    Returns:
        Validated DataFrame with columns: text, language, sentiment.
    """
    logger.info(f"Loading {split_name} split from: {csv_path}")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Processed CSV not found: {csv_path}\n"
            "Run scripts/build_processed_datasets.py first."
        )

    df = pd.read_csv(csv_path, usecols=list(REQUIRED_COLUMNS), dtype=str)

    # Validate schema
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {split_name} CSV: {missing}")

    # Type coerce
    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
    invalid_sentiment = df["sentiment"].isna() | ~df["sentiment"].isin([0, 1, 2])
    if invalid_sentiment.any():
        n_bad = invalid_sentiment.sum()
        logger.warning(f"Dropping {n_bad} rows with invalid sentiment in {split_name}.")
        df = df[~invalid_sentiment].copy()

    df["sentiment"] = df["sentiment"].astype(int)

    # Drop empty text
    empty_mask = df["text"].isna() | (df["text"].str.strip() == "")
    if empty_mask.any():
        logger.warning(f"Dropping {empty_mask.sum()} empty-text rows in {split_name}.")
        df = df[~empty_mask].copy()

    df["text"] = df["text"].astype(str)
    df["language"] = df["language"].astype(str)

    # Validate languages
    unknown_langs = set(df["language"].unique()) - set(LANGUAGE_CODES)
    if unknown_langs:
        logger.warning(f"Unknown language codes in {split_name}: {unknown_langs} -- dropping.")
        df = df[df["language"].isin(LANGUAGE_CODES)].copy()

    df = df.reset_index(drop=True)

    if smoke_test:
        # Sample ~1% per language (min 200, max 5000) for fast iteration
        parts = []
        for lang in LANGUAGE_CODES:
            sub = df[df["language"] == lang]
            if len(sub) == 0:
                continue
            n = max(min(200, len(sub)), min(5000, max(200, int(len(sub) * 0.01))))
            parts.append(sub.sample(n=min(n, len(sub)), random_state=DEFAULT_SEED))
        df = pd.concat(parts, ignore_index=True)
        logger.info(f"[SMOKE TEST] {split_name}: reduced to {len(df):,} rows")

    if pilot_fraction is not None:
        if split_name != "train":
            raise ValueError("Pilot sampling is only permitted for the training split.")
        # Stratify by language so the controlled pilot retains every language;
        # the unchanged language sampler still determines epoch draws.
        parts = []
        for lang in LANGUAGE_CODES:
            sub = df[df["language"] == lang]
            if len(sub) == 0:
                continue
            n = max(1, int(round(len(sub) * pilot_fraction)))
            parts.append(sub.sample(n=n, random_state=seed))
        df = pd.concat(parts, ignore_index=True)
        logger.info(
            f"[PILOT] {split_name}: deterministically reduced to {len(df):,} rows "
            f"({len(df) / sum(len(p) / pilot_fraction for p in parts) * 100:.2f}% approx.)"
        )

    # Log distribution
    logger.info(f"{split_name} split loaded: {len(df):,} rows")
    lang_counts = df["language"].value_counts().to_dict()
    for lang in LANGUAGE_CODES:
        logger.info(f"  {lang}: {lang_counts.get(lang, 0):>8,} records")

    return df


# =============================================================================
# 3. PYTORCH DATASET
# =============================================================================

class SentimentDataset(Dataset):
    """
    Flat PyTorch Dataset wrapping the processed training or validation DataFrame.

    Tokenization is performed lazily (per __getitem__) using a pre-loaded
    HuggingFace tokenizer to avoid storing a full token tensor array in RAM.
    """

    def __init__(self, df: "pd.DataFrame", tokenizer: Any, max_length: int = DEFAULT_MAX_LENGTH) -> None:
        self.texts: List[str] = df["text"].tolist()
        self.languages: List[str] = df["language"].tolist()
        self.labels: List[int] = df["sentiment"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "language": self.languages[idx],
        }


# =============================================================================
# 4. LANGUAGE-SAMPLED DATALOADER
# =============================================================================

def build_language_sampled_weights(languages: List[str], alpha: float) -> np.ndarray:
    """
    Compute per-example sampling weights according to DECISION-003.

    P(language_i) = n_i^alpha / sum_j(n_j^alpha)

    Each example is assigned a weight = (target language probability) / (raw language proportion).
    This is passed to WeightedRandomSampler to draw from the smoothed distribution.
    """
    lang_counts: Dict[str, int] = defaultdict(int)
    for lang in languages:
        lang_counts[lang] += 1

    present_langs = sorted(lang_counts.keys())
    counts = np.array([lang_counts[l] for l in present_langs], dtype=float)
    smoothed = counts ** alpha
    probs = smoothed / smoothed.sum()
    lang_prob = {l: p for l, p in zip(present_langs, probs)}

    total = len(languages)
    example_weights = np.array(
        [lang_prob[l] / (lang_counts[l] / total) for l in languages],
        dtype=np.float32,
    )

    logger.info(f"Language sampling weights (DECISION-003, alpha={alpha:.2f}):")
    for l in present_langs:
        raw_pct = lang_counts[l] / total * 100
        sampled_pct = lang_prob[l] * 100
        logger.info(f"  {l}: raw {raw_pct:5.2f}% -> sampled {sampled_pct:5.2f}%  ({lang_counts[l]:,} records)")

    return example_weights


def build_train_dataloader(
    df: "pd.DataFrame",
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    alpha: float,
    seed: int,
    smoke_test: bool = False,
) -> DataLoader:
    """Build a DataLoader with language-smoothed WeightedRandomSampler."""
    dataset = SentimentDataset(df, tokenizer, max_length)
    example_weights = build_language_sampled_weights(df["language"].tolist(), alpha)

    num_samples = len(dataset)
    if smoke_test:
        num_samples = 2 * batch_size

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(example_weights),
        num_samples=num_samples,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_val_dataloader(
    df: "pd.DataFrame",
    tokenizer: Any,
    max_length: int,
    batch_size: int,
) -> DataLoader:
    """Build a sequential (un-sampled) DataLoader for validation."""
    dataset = SentimentDataset(df, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


# =============================================================================
# 5. CLASS-WEIGHTED LOSS (DECISION-004)
# =============================================================================

def build_language_loss_fns(
    train_df: "pd.DataFrame",
    device: torch.device,
) -> Dict[str, torch.nn.CrossEntropyLoss]:
    """
    Build one CrossEntropyLoss criterion per language with DECISION-004 weights.

    calculate_class_weights() takes a SINGLE-LANGUAGE {class_id: count} dict and
    returns a result dict with key "final_weights" = {0: w0, 1: w1, 2: w2}.
    We call it once per language and collect the weight tensors.
    """
    logger.info("Computing per-language class weights (DECISION-004)...")

    loss_fns: Dict[str, torch.nn.CrossEntropyLoss] = {}
    for lang in LANGUAGE_CODES:
        sub = train_df[train_df["language"] == lang]
        if len(sub) == 0:
            logger.warning(f"  Language '{lang}' has zero training records -- skipping loss fn.")
            continue

        # Build per-class counts for this single language
        counts = {c: int((sub["sentiment"] == c).sum()) for c in [0, 1, 2]}

        # Call the per-language calculator (raises ValueError for zero counts)
        result = calculate_class_weights(counts, smoothing="sqrt")
        fw = result["final_weights"]   # {0: w0, 1: w1, 2: w2}

        weight_list = [fw[0], fw[1], fw[2]]
        weight_tensor = torch.tensor(weight_list, dtype=torch.float32, device=device)
        loss_fns[lang] = torch.nn.CrossEntropyLoss(weight=weight_tensor)
        logger.info(
            f"  {lang}: counts={counts} | weights = [{fw[0]:.6f}, {fw[1]:.6f}, {fw[2]:.6f}]"
        )

    return loss_fns


# =============================================================================
# 6. METRICS
# =============================================================================

def compute_metrics(
    all_labels: List[int],
    all_preds: List[int],
    all_languages: List[str],
    prefix: str = "val",
) -> Dict[str, Any]:
    """Compute overall and per-language classification metrics."""
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    metrics: Dict[str, Any] = {
        f"{prefix}/macro_f1": round(float(macro_f1), 6),
        f"{prefix}/weighted_f1": round(float(weighted_f1), 6),
    }

    lang_metrics: Dict[str, Any] = {}
    for lang in LANGUAGE_CODES:
        indices = [i for i, l in enumerate(all_languages) if l == lang]
        if not indices:
            continue
        y_true = [all_labels[i] for i in indices]
        y_pred = [all_preds[i] for i in indices]
        lf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        lang_metrics[lang] = round(float(lf1), 6)

    metrics[f"{prefix}/per_lang_macro_f1"] = lang_metrics

    report = classification_report(
        all_labels, all_preds, target_names=LABEL_NAMES, zero_division=0,
    )
    metrics[f"{prefix}/classification_report"] = report
    metrics[f"{prefix}/confusion_matrix"] = confusion_matrix(
        all_labels, all_preds, labels=[0, 1, 2]
    ).tolist()

    return metrics


# =============================================================================
# 7. TRAINING LOOP
# =============================================================================

def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    loss_fns: Dict[str, torch.nn.CrossEntropyLoss],
    device: torch.device,
    epoch: int,
    max_grad_norm: float,
    smoke_test: bool = False,
    log_every: int = 200,
) -> Dict[str, float]:
    """One full training epoch. Returns dict with train/loss."""
    model.train()
    total_loss = 0.0
    n_steps = 0
    t0 = time.time()

    for step, batch in enumerate(loader):
        if smoke_test and step >= 2:
            logger.info("[SMOKE TEST] Stopping train epoch after 2 steps.")
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        languages = batch["language"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (B, 3)

        # Per-language class-weighted loss: group examples by language in batch
        batch_loss = torch.tensor(0.0, device=device)
        n_in_batch = 0

        for lang in set(languages):
            idx = [i for i, l in enumerate(languages) if l == lang]
            if not idx:
                continue
            lang_idx = torch.tensor(idx, device=device)
            lang_logits = logits[lang_idx]
            lang_labels = labels[lang_idx]
            loss_fn = loss_fns.get(lang, torch.nn.CrossEntropyLoss())
            lang_loss = loss_fn(lang_logits, lang_labels)
            batch_loss = batch_loss + lang_loss * len(idx)
            n_in_batch += len(idx)

        batch_loss = batch_loss / n_in_batch

        optimizer.zero_grad()
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()

        total_loss += batch_loss.item()
        n_steps += 1

        if (step + 1) % log_every == 0:
            elapsed = time.time() - t0
            avg_loss = total_loss / n_steps
            lr_now = optimizer.param_groups[0]["lr"]
            logger.info(
                f"  Epoch {epoch} | Step {step+1} | loss={avg_loss:.4f} | lr={lr_now:.2e} | elapsed={elapsed:.1f}s"
            )

    mean_loss = total_loss / max(n_steps, 1)
    return {"train/loss": round(mean_loss, 6), "train/steps": n_steps}


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fns: Dict[str, torch.nn.CrossEntropyLoss],
    smoke_test: bool = False,
) -> Tuple[Dict[str, Any], float]:
    """Full validation pass. Returns (metrics_dict, macro_f1)."""
    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_languages: List[str] = []
    total_loss = 0.0
    n_examples = 0

    with torch.no_grad():
        for step, batch in enumerate(loader):
            if smoke_test and step >= 4:
                logger.info("[SMOKE TEST] Stopping eval after 4 steps.")
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]
            languages = batch["language"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = outputs.logits.argmax(dim=-1).cpu().tolist()

            for lang in set(languages):
                idx = [i for i, l in enumerate(languages) if l == lang]
                lang_idx = torch.tensor(idx, device=device)
                total_loss += loss_fns[lang](logits[lang_idx], labels.to(device)[lang_idx]).item() * len(idx)
                n_examples += len(idx)

            all_preds.extend(preds)
            all_labels.extend(labels.tolist())
            all_languages.extend(languages)

    metrics = compute_metrics(all_labels, all_preds, all_languages, prefix="val")
    metrics["val/loss"] = round(total_loss / max(n_examples, 1), 6)
    macro_f1 = metrics["val/macro_f1"]
    return metrics, macro_f1


# =============================================================================
# 8. CHECKPOINT HELPERS
# =============================================================================

def save_checkpoint(model: torch.nn.Module, tokenizer: Any, out_dir: str, label: str) -> None:
    """Save model and tokenizer to out_dir/label/."""
    dest = os.path.join(out_dir, label)
    os.makedirs(dest, exist_ok=True)
    model.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    logger.info(f"Checkpoint saved -> {dest}")


def append_log(log_path: str, record: Dict[str, Any]) -> None:
    """Append one JSON record to the training log (JSON Lines format)."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# =============================================================================
# 9. ARGUMENT PARSING
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune MuRIL for multilingual sentiment analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL, help="HuggingFace model identifier.")
    parser.add_argument("--run-name", default=None, help="Name for this run (checkpoint subdirectory).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Per-GPU batch size.")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Initial AdamW learning rate.")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="Max tokenization length (DECISION: 128).")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Language sampling exponent (DECISION-003: 0.5).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global random seed.")
    parser.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO, help="Warmup fraction of total steps.")
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY, help="AdamW weight decay.")
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM, help="Gradient clipping norm.")
    parser.add_argument("--smoke-test", action="store_true", help="1-epoch, 2-step smoke test on tiny data sample.")
    parser.add_argument("--pilot", action="store_true", help="One epoch on a deterministic ~1%% training subset and full validation.")
    parser.add_argument("--checkpoint-dir", default=CHECKPOINT_BASE, help="Base directory for checkpoints.")
    parser.add_argument("--log-every", type=int, default=200, help="Log training loss every N steps.")
    return parser.parse_args()


# =============================================================================
# 10. MAIN
# =============================================================================

def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = args.model_name.replace("/", "_")
    run_name = args.run_name or f"{model_slug}_{ts}"
    if args.smoke_test:
        run_name = f"smoke_{run_name}"

    out_dir = os.path.join(args.checkpoint_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "training_log.jsonl")

    logger.info("=" * 70)
    logger.info("MuRIL Multilingual Sentiment Fine-Tuning")
    logger.info(f"  Run name:   {run_name}")
    logger.info(f"  Model:      {args.model_name}")
    logger.info(f"  max_length: {args.max_length}")
    logger.info(f"  alpha:      {args.alpha}")
    logger.info(f"  Epochs:     {args.epochs}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  LR:         {args.lr}")
    logger.info(f"  Seed:       {args.seed}")
    logger.info(f"  Smoke test: {args.smoke_test}")
    logger.info(f"  Output dir: {out_dir}")
    logger.info("=" * 70)

    config = vars(args)
    config["run_name"] = run_name
    config["timestamp"] = ts
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load data
    train_df = load_split(
        TRAIN_CSV, "train", smoke_test=args.smoke_test,
        pilot_fraction=0.01 if args.pilot else None, seed=args.seed,
    )
    val_df = load_split(VAL_CSV, "val", smoke_test=args.smoke_test, seed=args.seed)

    # Tokenizer and model
    logger.info(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    logger.info(f"  Vocab size: {tokenizer.vocab_size:,}")

    logger.info(f"Loading model: {args.model_name} (num_labels={NUM_LABELS})")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
        label2id={"Negative": 0, "Neutral": 1, "Positive": 2},
    )
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total parameters:     {n_params:,}")
    logger.info(f"  Trainable parameters: {n_trainable:,}")

    # DataLoaders
    train_loader = build_train_dataloader(
        train_df, tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        alpha=args.alpha,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )
    val_loader = build_val_dataloader(val_df, tokenizer, max_length=args.max_length, batch_size=args.batch_size)

    # Per-language loss functions
    loss_fns = build_language_loss_fns(train_df, device)

    # Optimizer and scheduler
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    logger.info(f"Optimizer: AdamW | Total steps: {total_steps:,} | Warmup steps: {warmup_steps:,}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    run_t0 = time.time()

    # Training loop
    best_macro_f1 = -1.0
    best_epoch = -1
    n_actual_epochs = 1 if args.smoke_test else args.epochs

    for epoch in range(1, n_actual_epochs + 1):
        logger.info(f"\n{'--' * 35}")
        logger.info(f"EPOCH {epoch}/{n_actual_epochs}")
        logger.info(f"{'--' * 35}")

        t0 = time.time()
        train_metrics = train_epoch(
            model=model, loader=train_loader, optimizer=optimizer, scheduler=scheduler,
            loss_fns=loss_fns, device=device, epoch=epoch,
            max_grad_norm=args.max_grad_norm, smoke_test=args.smoke_test, log_every=args.log_every,
        )
        train_elapsed = time.time() - t0
        logger.info(f"Train epoch {epoch} done | loss={train_metrics['train/loss']:.4f} | time={train_elapsed:.1f}s")

        val_metrics, macro_f1 = evaluate(
            model=model, loader=val_loader, device=device, loss_fns=loss_fns,
            smoke_test=args.smoke_test,
        )
        logger.info(f"Val epoch {epoch} done | macro_f1={macro_f1:.4f} | weighted_f1={val_metrics['val/weighted_f1']:.4f}")

        per_lang = val_metrics.get("val/per_lang_macro_f1", {})
        for lang, lf1 in per_lang.items():
            logger.info(f"  {lang}: macro_f1={lf1:.4f}")

        logger.info("\n" + val_metrics.get("val/classification_report", ""))

        log_record = {
            "epoch": epoch,
            "timestamp": datetime.now().isoformat(),
            **train_metrics,
            **{k: v for k, v in val_metrics.items() if k != "val/classification_report"},
        }
        append_log(log_path, log_record)

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            save_checkpoint(model, tokenizer, out_dir, "best_model")
            logger.info(f"  *** New best macro_f1={best_macro_f1:.4f} at epoch {best_epoch} ***")

    save_checkpoint(model, tokenizer, out_dir, "last_model")
    total_elapsed = time.time() - run_t0
    run_summary = {
        "total_training_time_seconds": round(total_elapsed, 3),
        "train_steps_per_second": round(train_metrics["train/steps"] / train_elapsed, 4),
        "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "gpu_peak_memory_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None,
        "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2) if device.type == "cuda" else None,
        "checkpoint_saved": os.path.isdir(os.path.join(out_dir, "last_model")),
    }
    with open(os.path.join(out_dir, "pilot_summary.json" if args.pilot else "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump({**run_summary, **train_metrics, **val_metrics}, f, indent=2)
    logger.info(f"Run summary: {run_summary}")

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  Best val macro_f1: {best_macro_f1:.4f} (epoch {best_epoch})")
    logger.info(f"  Best model:        {os.path.join(out_dir, 'best_model')}")
    logger.info(f"  Last model:        {os.path.join(out_dir, 'last_model')}")
    logger.info(f"  Training log:      {log_path}")
    logger.info("=" * 70)

    if args.smoke_test:
        logger.info("\n[SMOKE TEST PASSED] Full pipeline ran end-to-end successfully.")
        logger.info("  -> Tokenizer loaded, model loaded, DataLoader built, loss computed, backward ran, checkpoint saved.")


if __name__ == "__main__":
    main()
