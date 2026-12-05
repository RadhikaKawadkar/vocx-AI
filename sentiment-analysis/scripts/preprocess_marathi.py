"""
preprocess_marathi.py — In-Memory Ingestion, Canonical Mapping, Safe Normalization,
and Deduplication for Marathi Dataset (L3Cube-MahaSent-MD).

Part of Member 4 — Sentiment Analysis (Project VOCX AI).

This script performs:
1. Ingestion of raw Marathi CSV dataset from official splits:
   - MahaSent_All_Train.csv -> source_split="train"
   - MahaSent_All_Val.csv   -> source_split="val"
   - MahaSent_All_Test.csv  -> source_split="test"
2. Canonical label mapping:
   - raw -1 -> sentiment 0 (Negative)
   - raw 0  -> sentiment 1 (Neutral)
   - raw 1  -> sentiment 2 (Positive)
3. Standardization into canonical schema:
   - text, language="mr", sentiment, source_dataset="l3cube_mahasent_md", source_split
4. Safe conservative text normalization following Section 5 of preprocessing_spec.md:
   - HTML entity decoding
   - Residual HTML tag removal
   - URL masking with [URL] token
   - Unicode NFC normalization
   - Whitespace collapse and strip
   - Preservation of Marathi script, code-mixed Latin words, numbers, punctuation, emojis
   - Exclusion of records becoming empty
5. Deduplication following Section 6 of preprocessing_spec.md:
   - Step A: Group by normalized text across ALL records.
   - Step B: Exclude ALL copies of texts with conflicting sentiment labels.
   - Step C: Remove same-label duplicates within each official split (keep first).
   - Step D: Resolve cross-split duplicates with priority order: test > val > train.
6. Programmatic QC checks and verification.

NOTE: All operations remain in-memory. No processed files are written to disk.
"""

import html
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd


# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Project paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_MARATHI_DIR = PROJECT_ROOT / "data" / "raw" / "marathi"

RAW_FILES = {
    "train": RAW_MARATHI_DIR / "MahaSent_All_Train.csv",
    "val": RAW_MARATHI_DIR / "MahaSent_All_Val.csv",
    "test": RAW_MARATHI_DIR / "MahaSent_All_Test.csv",
}

# Approved canonical label mapping for Marathi (L3Cube-MahaSent-MD)
# raw -1 -> 0 (Negative), raw 0 -> 1 (Neutral), raw 1 -> 2 (Positive)
MARATHI_LABEL_MAP = {
    -1: 0,
    0: 1,
    1: 2,
}

LABEL_NAMES = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

# Pre-compiled regular expressions for safe text normalization
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def load_raw_marathi_splits():
    """
    Step 1 & 2: Load the raw CSV files for official train, val, and test splits.
    
    Why: L3Cube-MahaSent-MD provides pre-defined official splits (Train / Val / Test).
    We ingest them directly and preserve their official split provenance.
    """
    raw_splits = {}
    for split_name, file_path in RAW_FILES.items():
        if not file_path.exists():
            raise FileNotFoundError(f"Marathi raw file not found at: {file_path}")
        df = pd.read_csv(file_path)
        raw_splits[split_name] = df
    return raw_splits


def normalize_text(text: str) -> str:
    """
    Apply conservative, safe text normalization to a single string.

    Rules from Section 5 of preprocessing_spec.md:
    1. Decode HTML entities (&amp; -> &, &quot; -> ", etc.).
    2. Strip residual HTML tags (<br>, </p>, etc.).
    3. Replace URLs (https?://... or www....) with [URL].
    4. Unicode NFC normalization (canonical composition for Devanagari script).
    5. Collapse repeated whitespace and replace newlines/carriage returns with a single space.
    6. Strip leading and trailing whitespace.

    Preserves:
    - Marathi Devanagari characters, Latin code-mixing, emojis, punctuation, numbers.
    - Does NOT lowercase, stem, lemmatize, transliterate, or remove stopwords.
    """
    if not isinstance(text, str) or not text:
        return ""

    # Step 1: Decode HTML entities
    text = html.unescape(text)

    # Step 2: Strip residual HTML tags
    text = HTML_TAG_PATTERN.sub(" ", text)

    # Step 3: Replace URLs with [URL] token
    text = URL_PATTERN.sub("[URL]", text)

    # Step 4: Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)

    # Step 5: Collapse whitespace runs (newlines, tabs, spaces)
    text = WHITESPACE_PATTERN.sub(" ", text)

    # Step 6: Strip leading and trailing whitespace
    return text.strip()


def ingest_and_normalize(raw_splits):
    """
    Convert raw DataFrames into canonical in-memory records and apply normalization.
    
    Tracks:
    - Raw counts per split
    - Records changed by normalization per split
    - Records becoming empty (excluded) per split
    """
    ingest_stats = {
        "raw_counts": {},
        "total_raw": 0,
        "changed_counts": {"train": 0, "val": 0, "test": 0},
        "empty_counts": {"train": 0, "val": 0, "test": 0},
        "total_empty": 0,
    }

    normalized_splits = {"train": [], "val": [], "test": []}

    for split_name, df in raw_splits.items():
        raw_count = len(df)
        ingest_stats["raw_counts"][split_name] = raw_count
        ingest_stats["total_raw"] += raw_count

        for _, row in df.iterrows():
            raw_text = row["text"]
            raw_label = row["label"]

            # Filter malformed or unsupported labels
            if raw_label not in MARATHI_LABEL_MAP:
                continue

            cleaned_text = normalize_text(raw_text)

            # Exclude records that become empty after cleaning
            if not cleaned_text:
                ingest_stats["empty_counts"][split_name] += 1
                ingest_stats["total_empty"] += 1
                continue

            # Check if normalization altered content
            if cleaned_text != str(raw_text):
                ingest_stats["changed_counts"][split_name] += 1

            record = {
                "text": cleaned_text,
                "language": "mr",
                "sentiment": MARATHI_LABEL_MAP[raw_label],
                "source_dataset": "l3cube_mahasent_md",
                "source_split": split_name,
            }
            normalized_splits[split_name].append(record)

    return normalized_splits, ingest_stats


def deduplicate_marathi(normalized_splits):
    """
    Apply deduplication strictly following Section 6 of preprocessing_spec.md:

    Step 1: Group records across ALL splits by normalized text.
    Step 2: Detect label conflicts across all records:
            - If identical normalized text has conflicting sentiment labels,
              exclude ALL instances across all splits.
    Step 3: Within each official split, remove same-label duplicates:
            - Retain the first occurrence, discard subsequent occurrences.
    Step 4: Check cross-split duplicates with priority order: test > val > train:
            - If identical normalized text occurs in multiple splits:
              keep copy in higher-priority split, remove from lower-priority splits.
    """
    # Collect all records to evaluate global label conflicts
    all_records = (
        normalized_splits["train"]
        + normalized_splits["val"]
        + normalized_splits["test"]
    )

    text_to_records = defaultdict(list)
    for r in all_records:
        text_to_records[r["text"]].append(r)

    # Step 2: Global label conflict detection
    conflicting_texts = set()
    records_excluded_conflicts = 0

    for text, group in text_to_records.items():
        distinct_labels = {r["sentiment"] for r in group}
        if len(distinct_labels) > 1:
            conflicting_texts.add(text)
            records_excluded_conflicts += len(group)

    # Step 3: Within-split same-label deduplication (excluding conflicting texts)
    within_split_dups_removed = 0
    split_after_within = {}

    for s in ["train", "val", "test"]:
        seen_texts = set()
        kept_records = []
        for r in normalized_splits[s]:
            # Skip conflicting texts
            if r["text"] in conflicting_texts:
                continue

            # Within-split duplicate check
            if r["text"] in seen_texts:
                within_split_dups_removed += 1
            else:
                seen_texts.add(r["text"])
                kept_records.append(r)
        split_after_within[s] = kept_records

    # Step 4: Cross-split duplicate resolution (priority: test > val > train)
    # Test split has highest priority: retain all conflict-free within-unique test records
    final_test = split_after_within["test"]
    test_texts = {r["text"] for r in final_test}

    # Val split has second priority: retain if not in test
    cross_split_dups_removed = 0
    final_val = []
    val_texts = set()

    for r in split_after_within["val"]:
        if r["text"] in test_texts:
            cross_split_dups_removed += 1
        else:
            final_val.append(r)
            val_texts.add(r["text"])

    # Train split has lowest priority: retain if neither in test nor in val
    final_train = []
    for r in split_after_within["train"]:
        if r["text"] in test_texts or r["text"] in val_texts:
            cross_split_dups_removed += 1
        else:
            final_train.append(r)

    final_splits = {
        "train": final_train,
        "val": final_val,
        "test": final_test,
    }

    dedup_stats = {
        "conflicting_text_groups": len(conflicting_texts),
        "records_excluded_conflicts": records_excluded_conflicts,
        "within_split_dups_removed": within_split_dups_removed,
        "cross_split_dups_removed": cross_split_dups_removed,
        "final_train_count": len(final_train),
        "final_val_count": len(final_val),
        "final_test_count": len(final_test),
        "final_total_count": len(final_train) + len(final_val) + len(final_test),
    }

    return final_splits, dedup_stats


def run_marathi_qc(raw_splits, normalized_splits, final_splits, ingest_stats, dedup_stats):
    """
    Execute all programmatic QC checks for Marathi preprocessing:
    - all labels are in {0, 1, 2}
    - all text is non-empty
    - language is 'mr'
    - source_dataset is 'l3cube_mahasent_md'
    - source_split matches the original official split
    - no normalized duplicate remains within any split
    - no normalized text remains across multiple splits
    - exact record conservation: raw_total - empty - conflicts - within_dups - cross_dups == final_total
    - canonical schema is correct
    - raw files remain untouched
    """
    valid_labels = {0, 1, 2}
    expected_fields = {"text", "language", "sentiment", "source_dataset", "source_split"}

    # 1. Per-record checks across all final splits
    for s_name, records in final_splits.items():
        seen_within = set()
        for idx, r in enumerate(records):
            # Schema structure
            assert set(r.keys()) == expected_fields, f"{s_name}[{idx}]: Incorrect keys {set(r.keys())}"
            assert r["language"] == "mr", f"{s_name}[{idx}]: Invalid language '{r['language']}'"
            assert r["source_dataset"] == "l3cube_mahasent_md", f"{s_name}[{idx}]: Invalid source_dataset"
            assert r["source_split"] == s_name, f"{s_name}[{idx}]: Mismatched source_split '{r['source_split']}'"
            assert r["sentiment"] in valid_labels, f"{s_name}[{idx}]: Invalid sentiment {r['sentiment']}"
            assert isinstance(r["text"], str) and len(r["text"]) > 0, f"{s_name}[{idx}]: Empty text"

            # Within-split uniqueness
            assert r["text"] not in seen_within, f"{s_name}[{idx}]: Duplicate text found within split"
            seen_within.add(r["text"])

    # 2. Cross-split uniqueness check (zero cross-split text leakage)
    train_texts = {r["text"] for r in final_splits["train"]}
    val_texts = {r["text"] for r in final_splits["val"]}
    test_texts = {r["text"] for r in final_splits["test"]}

    assert len(train_texts & val_texts) == 0, "Leakage detected between train and val"
    assert len(train_texts & test_texts) == 0, "Leakage detected between train and test"
    assert len(val_texts & test_texts) == 0, "Leakage detected between val and test"

    # 3. Exact mathematical conservation of records
    expected_final_total = (
        ingest_stats["total_raw"]
        - ingest_stats["total_empty"]
        - dedup_stats["records_excluded_conflicts"]
        - dedup_stats["within_split_dups_removed"]
        - dedup_stats["cross_split_dups_removed"]
    )
    assert dedup_stats["final_total_count"] == expected_final_total, (
        f"Record count conservation failed: expected {expected_final_total}, got {dedup_stats['final_total_count']}"
    )

    # 4. Raw file integrity check (confirm raw files still match original row counts)
    for s_name, f_path in RAW_FILES.items():
        disk_count = len(pd.read_csv(f_path))
        assert disk_count == ingest_stats["raw_counts"][s_name], f"Raw file {f_path.name} was modified!"

    return True


def main():
    print("=" * 75)
    print("MARATHI PREPROCESSING PILOT: L3Cube-MahaSent-MD")
    print("=" * 75)

    # 1. Load raw CSV splits
    raw_splits = load_raw_marathi_splits()

    # 2. Ingest and normalize
    normalized_splits, ingest_stats = ingest_and_normalize(raw_splits)

    print("\n--- MARATHI INGESTION ---")
    print(f"Raw train count:      {ingest_stats['raw_counts']['train']:,}")
    print(f"Raw validation count: {ingest_stats['raw_counts']['val']:,}")
    print(f"Raw test count:       {ingest_stats['raw_counts']['test']:,}")
    print(f"Total raw count:      {ingest_stats['total_raw']:,}")

    print("\n--- NORMALIZATION ---")
    print(f"Train records changed:      {ingest_stats['changed_counts']['train']:,}")
    print(f"Validation records changed: {ingest_stats['changed_counts']['val']:,}")
    print(f"Test records changed:       {ingest_stats['changed_counts']['test']:,}")
    print(f"Records becoming empty:     {ingest_stats['total_empty']:,}")

    # 3. Apply deduplication (conflict exclusion -> within-split dedup -> cross-split dedup)
    final_splits, dedup_stats = deduplicate_marathi(normalized_splits)

    print("\n--- DEDUPLICATION ---")
    print(f"Conflicting text groups:                  {dedup_stats['conflicting_text_groups']:,}")
    print(f"Records excluded due to label conflicts:  {dedup_stats['records_excluded_conflicts']:,}")
    print(f"Same-label within-split duplicates removed: {dedup_stats['within_split_dups_removed']:,}")
    print(f"Cross-split duplicates removed:           {dedup_stats['cross_split_dups_removed']:,}")
    print(f"Final train count:                        {dedup_stats['final_train_count']:,}")
    print(f"Final validation count:                   {dedup_stats['final_val_count']:,}")
    print(f"Final test count:                         {dedup_stats['final_test_count']:,}")
    print(f"Final total count:                        {dedup_stats['final_total_count']:,}")

    # 4. Sentiment counts per split
    train_counts = Counter(r["sentiment"] for r in final_splits["train"])
    val_counts = Counter(r["sentiment"] for r in final_splits["val"])
    test_counts = Counter(r["sentiment"] for r in final_splits["test"])

    print("\nTRAIN")
    print(f"Negative: {train_counts[0]:,} ({train_counts[0]/len(final_splits['train'])*100:.2f}%)")
    print(f"Neutral:  {train_counts[1]:,} ({train_counts[1]/len(final_splits['train'])*100:.2f}%)")
    print(f"Positive: {train_counts[2]:,} ({train_counts[2]/len(final_splits['train'])*100:.2f}%)")

    print("\nVALIDATION")
    print(f"Negative: {val_counts[0]:,} ({val_counts[0]/len(final_splits['val'])*100:.2f}%)")
    print(f"Neutral:  {val_counts[1]:,} ({val_counts[1]/len(final_splits['val'])*100:.2f}%)")
    print(f"Positive: {val_counts[2]:,} ({val_counts[2]/len(final_splits['val'])*100:.2f}%)")

    print("\nTEST")
    print(f"Negative: {test_counts[0]:,} ({test_counts[0]/len(final_splits['test'])*100:.2f}%)")
    print(f"Neutral:  {test_counts[1]:,} ({test_counts[1]/len(final_splits['test'])*100:.2f}%)")
    print(f"Positive: {test_counts[2]:,} ({test_counts[2]/len(final_splits['test'])*100:.2f}%)")

    # 5. Programmatic QC checks
    qc_passed = run_marathi_qc(
        raw_splits, normalized_splits, final_splits, ingest_stats, dedup_stats
    )

    print("\n--- PROGRAMMATIC QC CHECKS ---")
    print("  [x] all labels are in {0, 1, 2}")
    print("  [x] all text is non-empty")
    print("  [x] language is 'mr'")
    print("  [x] source_dataset is 'l3cube_mahasent_md'")
    print("  [x] source_split matches the original official split")
    print("  [x] no normalized duplicate remains within any split")
    print("  [x] no normalized text remains across multiple splits")
    print("  [x] exact record conservation: zero unexpected lost records")
    print("  [x] canonical schema is correct")
    print("  [x] raw files remain untouched")

    if qc_passed:
        print("\nProgrammatic Marathi preprocessing verification: PASSED")

    print("\n" + "=" * 75)
    print("Marathi preprocessing pilot completed successfully. No files written to disk.")
    print("=" * 75)


if __name__ == "__main__":
    main()
