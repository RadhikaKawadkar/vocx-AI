"""
check_tokenizer.py — Multilingual Tokenizer Spot-Check Diagnostic

Part of Member 4 — Sentiment Analysis (Project VOCX AI).
Compares google/muril-base-cased vs. ai4bharat/IndicBERTv2-MLM-only across 6 languages:
Hindi (hi), Marathi (mr), Bengali (bn), Telugu (te), Tamil (ta), English (en).

PURPOSE:
    Evaluate vocabulary coverage, subword fragmentation, [UNK] token rates, and
    length distribution (specifically regarding max_length=128) on deterministic
    50-sample draws per language from the raw datasets.

CONSTRAINTS:
    - Reads raw dataset files without modification.
    - Applies approved text normalization policy before tokenization.
    - Does NOT train any model.
    - Does NOT modify raw data, processed data, or existing scripts.
"""

import html
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Tuple
import unicodedata
import xml.etree.ElementTree as ET

# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

# Project root paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Approved normalization regexes
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")

LANG_CODES = ["hi", "mr", "bn", "te", "ta", "en"]
LANG_NAMES = {
    "hi": "Hindi",
    "mr": "Marathi",
    "bn": "Bengali",
    "te": "Telugu",
    "ta": "Tamil/Tanglish",
    "en": "English",
}

MODELS = {
    "MuRIL": "google/muril-base-cased",
    "IndicBERT v2": "ai4bharat/IndicBERTv2-MLM-only",
}


def normalize_text(text: str) -> str:
    """
    Apply project's approved text normalization policy:
    1. HTML entity decoding (html.unescape)
    2. HTML tag removal (<[^>]+>)
    3. URL masking ([URL])
    4. Unicode NFC normalization
    5. Whitespace collapse
    6. Leading/trailing whitespace strip
    Preserves: casing, emojis, numbers, punctuation, Indic characters, code-mixing.
    """
    if not isinstance(text, str) or not text:
        return ""
    text = html.unescape(text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub("[URL]", text)
    text = unicodedata.normalize("NFC", text)
    text = WHITESPACE_PATTERN.sub(" ", text)
    return text.strip()


def load_raw_samples(n_samples: int = 50, seed: int = 42) -> Dict[str, List[str]]:
    """
    Extract and normalize raw texts from data/raw/<lang>/ and draw
    n_samples deterministically per language using the specified seed.
    """
    raw_texts_by_lang: Dict[str, List[str]] = {}

    # 1. Hindi (IIT Patna XML)
    hi_xml = (
        RAW_DIR
        / "hindi"
        / "extracted"
        / "ReviewSentimentDataset-SentenceClassification"
        / "ReviewSentimentDataset-SentenceClassification.xml"
    )
    if not hi_xml.exists():
        hi_xml = RAW_DIR / "hindi" / "ReviewSentimentDataset-SentenceClassification.xml"
    tree = ET.parse(hi_xml)
    hi_raw = [
        el.find("text").text
        for el in tree.getroot().findall("sentence")
        if el.find("text") is not None and el.find("text").text
    ]
    raw_texts_by_lang["hi"] = hi_raw

    # 2. Marathi (L3Cube-MahaSent)
    mr_csv = RAW_DIR / "marathi" / "MahaSent_All_Train.csv"
    mr_df = pd.read_csv(mr_csv)
    raw_texts_by_lang["mr"] = mr_df["text"].dropna().astype(str).tolist()

    # 3. Bengali (SentNoB)
    bn_csv = RAW_DIR / "bengali" / "Train.csv"
    bn_df = pd.read_csv(bn_csv)
    raw_texts_by_lang["bn"] = bn_df["Data"].dropna().astype(str).tolist()

    # 4. Telugu (TEL-NLP Telugu Sentiment)
    te_csv = RAW_DIR / "telugu" / "Sentiment_train.csv"
    te_df = pd.read_csv(te_csv)
    raw_texts_by_lang["te"] = te_df["Sentence"].dropna().astype(str).tolist()

    # 5. Tamil (TamilSentiMix - tab delimited, no header: col 0 is label, col 1 is text)
    ta_tsv = RAW_DIR / "tamil" / "Tamil_first_ready_for_sentiment.csv"
    ta_df = pd.read_csv(ta_tsv, sep="\t", header=None)
    raw_texts_by_lang["ta"] = ta_df[1].dropna().astype(str).tolist()

    # 6. English (Yelp Review Full - parquet)
    en_parquet = RAW_DIR / "english" / "train-00000-of-00001.parquet"
    en_df = pd.read_parquet(en_parquet)
    raw_texts_by_lang["en"] = en_df["text"].dropna().astype(str).tolist()

    # Normalize and sample deterministically
    sampled_texts_by_lang: Dict[str, List[str]] = {}
    rng = random.Random(seed)

    for lang in LANG_CODES:
        raw_list = raw_texts_by_lang[lang]
        # Normalize and filter empty
        norm_list = [normalize_text(t) for t in raw_list]
        norm_list = [t for t in norm_list if t]

        if len(norm_list) < n_samples:
            raise ValueError(f"Insufficient texts for {lang}: {len(norm_list)} < {n_samples}")

        # Deterministic sample without replacement
        sample = rng.sample(norm_list, n_samples)
        sampled_texts_by_lang[lang] = sample

    return sampled_texts_by_lang


def evaluate_tokenizer_on_samples(
    model_name: str,
    hf_model_id: str,
    samples_by_lang: Dict[str, List[str]],
    max_length_threshold: int = 128,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """
    Evaluate a tokenizer across the sampled texts for all 6 languages.
    """
    print(f"Loading {model_name} tokenizer ({hf_model_id})...")
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    unk_id = tokenizer.unk_token_id

    metrics_by_lang: Dict[str, Dict[str, Any]] = {}
    details_by_lang: Dict[str, List[Dict[str, Any]]] = {}

    for lang in LANG_CODES:
        texts = samples_by_lang[lang]
        token_lengths: List[int] = []
        unk_counts: List[int] = []
        truncated_count: int = 0
        details: List[Dict[str, Any]] = []

        for text in texts:
            # Tokenize into subwords
            subwords = tokenizer.tokenize(text)
            # Encode with special tokens ([CLS], [SEP])
            input_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
            total_len = len(input_ids)
            num_unk = input_ids.count(unk_id)

            token_lengths.append(total_len)
            unk_counts.append(num_unk)
            if total_len > max_length_threshold:
                truncated_count += 1

            details.append({
                "text": text,
                "subwords": subwords,
                "input_ids": input_ids,
                "token_count": total_len,
                "unk_count": num_unk,
            })

        total_tokens = sum(token_lengths)
        total_unks = sum(unk_counts)
        unk_rate = (total_unks / total_tokens * 100.0) if total_tokens > 0 else 0.0
        samples_with_unk = sum(1 for u in unk_counts if u > 0)

        metrics_by_lang[lang] = {
            "samples": len(texts),
            "avg_tokens": float(np.mean(token_lengths)),
            "std_tokens": float(np.std(token_lengths)),
            "p50_tokens": float(np.percentile(token_lengths, 50)),
            "p95_tokens": float(np.percentile(token_lengths, 95)),
            "max_tokens": int(max(token_lengths)),
            "min_tokens": int(min(token_lengths)),
            "total_tokens": total_tokens,
            "total_unks": total_unks,
            "unk_rate_pct": unk_rate,
            "samples_with_unk": samples_with_unk,
            "truncated_at_128": truncated_count,
            "truncated_pct": (truncated_count / len(texts)) * 100.0,
        }
        details_by_lang[lang] = details

    return metrics_by_lang, details_by_lang


def print_metrics_table(model_name: str, metrics: Dict[str, Dict[str, Any]]):
    """Print formatted summary table for a model."""
    print("=" * 95)
    print(f"TOKENIZER EVALUATION: {model_name}")
    print("=" * 95)
    header = (
        f"{'Language':<16} | {'Samples':>7} | {'Avg Len':>8} | {'p95 Len':>8} | {'Max Len':>8} | "
        f"{'[UNK] Rate':>10} | {'UNK Samples':>11} | {'>128 Trunc':>11}"
    )
    print(header)
    print("-" * 95)
    for lang in LANG_CODES:
        m = metrics[lang]
        name = LANG_NAMES[lang]
        print(
            f"{name:<16} | {m['samples']:>7d} | {m['avg_tokens']:>8.1f} | {m['p95_tokens']:>8.1f} | {m['max_tokens']:>8d} | "
            f"{m['unk_rate_pct']:>9.3f}% | {m['samples_with_unk']:>4d}/{m['samples']:<4d} ({m['samples_with_unk']*2}%) | "
            f"{m['truncated_at_128']:>4d} ({m['truncated_pct']:>4.1f}%)"
        )
    print("-" * 95)


def print_side_by_side_comparison(
    muril_metrics: Dict[str, Dict[str, Any]],
    indicbert_metrics: Dict[str, Dict[str, Any]],
):
    """Print comparative table between MuRIL and IndicBERT v2."""
    print("\n" + "=" * 105)
    print("SIDE-BY-SIDE COMPARISON: MuRIL vs. IndicBERT v2")
    print("=" * 105)
    header = (
        f"{'Language':<16} | {'Avg Len (Mu / In)':>18} | {'p95 Len (Mu / In)':>18} | "
        f"{'[UNK] Rate (Mu / In)':>20} | {'>128 Trunc (Mu / In)':>20}"
    )
    print(header)
    print("-" * 105)
    for lang in LANG_CODES:
        name = LANG_NAMES[lang]
        mu = muril_metrics[lang]
        ib = indicbert_metrics[lang]
        avg_str = f"{mu['avg_tokens']:.1f} / {ib['avg_tokens']:.1f}"
        p95_str = f"{mu['p95_tokens']:.1f} / {ib['p95_tokens']:.1f}"
        unk_str = f"{mu['unk_rate_pct']:.2f}% / {ib['unk_rate_pct']:.2f}%"
        trunc_str = f"{mu['truncated_at_128']} ({mu['truncated_pct']:.0f}%) / {ib['truncated_at_128']} ({ib['truncated_pct']:.0f}%)"
        print(f"{name:<16} | {avg_str:>18} | {p95_str:>18} | {unk_str:>20} | {trunc_str:>20}")
    print("-" * 105)


def print_representative_examples(
    muril_details: Dict[str, List[Dict[str, Any]]],
    indicbert_details: Dict[str, List[Dict[str, Any]]],
    num_examples: int = 2,
):
    """
    Print representative tokenization examples for visual inspection across all 6 languages.
    """
    print("\n" + "=" * 95)
    print("REPRESENTATIVE TOKENIZATION EXAMPLES FOR VISUAL INSPECTION")
    print("=" * 95)

    for lang in LANG_CODES:
        name = LANG_NAMES[lang]
        print(f"\n{'#' * 40} {name.upper()} ({lang}) {'#' * 40}")

        for ex_idx in range(num_examples):
            mu_ex = muril_details[lang][ex_idx]
            ib_ex = indicbert_details[lang][ex_idx]
            text = mu_ex["text"]

            # Display snippet if text is very long
            display_text = text if len(text) <= 120 else text[:117] + "..."

            print(f"\n--- Example {ex_idx + 1} ---")
            print(f"Normalized Text: \"{display_text}\"")

            # MuRIL tokens snippet
            mu_sub = mu_ex["subwords"]
            mu_disp = mu_sub if len(mu_sub) <= 18 else mu_sub[:16] + ["..."]
            print(f"  [MuRIL]        Tokens: {mu_ex['token_count']:3d} | [UNK]: {mu_ex['unk_count']} | Subwords: {mu_disp}")

            # IndicBERT tokens snippet
            ib_sub = ib_ex["subwords"]
            ib_disp = ib_sub if len(ib_sub) <= 18 else ib_sub[:16] + ["..."]
            print(f"  [IndicBERT v2] Tokens: {ib_ex['token_count']:3d} | [UNK]: {ib_ex['unk_count']} | Subwords: {ib_disp}")


def main():
    print("Starting Multilingual Tokenizer Spot-Check...")
    print(f"Sample size: 50 texts per language (Seed=42)")
    print(f"Languages  : {', '.join(LANG_CODES)}")
    print(f"Threshold  : max_length=128\n")

    # Load 50 deterministic samples per language
    samples = load_raw_samples(n_samples=50, seed=42)
    print("50 samples per language successfully extracted and normalized.\n")

    # Evaluate MuRIL
    muril_metrics, muril_details = evaluate_tokenizer_on_samples(
        model_name="MuRIL",
        hf_model_id=MODELS["MuRIL"],
        samples_by_lang=samples,
        max_length_threshold=128,
    )

    # Evaluate IndicBERT v2
    indicbert_metrics, indicbert_details = evaluate_tokenizer_on_samples(
        model_name="IndicBERT v2",
        hf_model_id=MODELS["IndicBERT v2"],
        samples_by_lang=samples,
        max_length_threshold=128,
    )

    print()
    print_metrics_table("MuRIL (google/muril-base-cased)", muril_metrics)
    print()
    print_metrics_table("IndicBERT v2 (ai4bharat/IndicBERTv2-MLM-only)", indicbert_metrics)
    print_side_by_side_comparison(muril_metrics, indicbert_metrics)
    print_representative_examples(muril_details, indicbert_details, num_examples=2)

    print("\n" + "=" * 95)
    print("TOKENIZER SPOT-CHECK COMPLETED SUCCESSFULLY")
    print("=" * 95)


if __name__ == "__main__":
    main()
