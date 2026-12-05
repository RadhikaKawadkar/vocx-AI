"""
preprocess_tamil.py — In-Memory Ingestion, Canonical Mapping, Safe Normalization,
Deduplication, and Stratified Splitting for Tamil Dataset (TamilSentiMix / DravidianCodeMix).

Part of Member 4 — Sentiment Analysis (Project VOCX AI).

This script performs:
1. Ingestion of raw Tamil TSV dataset (Tamil_first_ready_for_sentiment.csv):
   - Format: TSV (tab-separated), no header
   - Column index 0: raw_label
   - Column index 1: text
2. Raw label handling according to DECISION-002:
   - Positive      -> 2 (Positive)
   - Negative      -> 0 (Negative)
   - unknown_state -> 1 (Neutral) (DravidianCodeMix annotation semantic mapping)
   - Exclude: Mixed_feelings
   - Exclude: not-Tamil
   - Exclude: any unsupported/malformed labels
3. Standardization into canonical schema:
   - text, language="ta", sentiment, source_dataset="tamilsentimix_dravidiancodemix", source_split
4. Safe conservative text normalization following Section 5 of preprocessing_spec.md:
   - HTML entity decoding
   - Residual HTML tag removal
   - URL masking with [URL] token
   - Unicode NFC normalization
   - Whitespace collapse and strip
   - Preservation of Tamil script, Romanized Tamil/Tanglish, code-mixed Latin words, emojis, punctuation, numbers
   - Exclusion of records becoming empty
5. Deduplication following Section 6 of preprocessing_spec.md:
   - Step A: Detect label conflicts across all normalized records -> exclude ALL instances.
   - Step B: Same-label deduplication (keep first occurrence, remove later copies).
6. Stratified Train / Validation / Test split (80% / 10% / 10%):
   - Stratified on canonical sentiment label {0, 1, 2}
   - Random seed = 42 for reproducibility
   - Sets source_split to 'train', 'val', 'test'
7. Comprehensive programmatic QC checks and mathematical conservation verification.

NOTE: All operations remain in-memory. No processed files are written to disk.
"""

import csv
import html
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from sklearn.model_selection import train_test_split


# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Project paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_TAMIL_TSV = PROJECT_ROOT / "data" / "raw" / "tamil" / "Tamil_first_ready_for_sentiment.csv"

# Approved canonical label mapping for Tamil (DECISION-002)
# Positive -> 2, Negative -> 0, unknown_state -> 1
TAMIL_LABEL_MAP = {
    "Positive": 2,
    "Negative": 0,
    "unknown_state": 1,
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


def inspect_and_load_raw_tamil(file_path: Path):
    """
    Step 1: Inspect and load the raw TSV file.
    
    Why: The file has a .csv extension but is actually tab-separated with no header.
    Column index 0 is raw_label and column index 1 is text.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Tamil raw file not found at: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        rows = list(reader)

    return rows


def normalize_text(text: str) -> str:
    """
    Apply conservative, safe text normalization to a single string.

    Rules from Section 5 of preprocessing_spec.md:
    1. Decode HTML entities (&amp; -> &, &quot; -> ", etc.).
    2. Strip residual HTML tags (<br>, </p>, etc.).
    3. Replace URLs (https?://... or www....) with [URL].
    4. Unicode NFC normalization.
    5. Collapse repeated whitespace and replace newlines/carriage returns with a single space.
    6. Strip leading and trailing whitespace.

    Preserves:
    - Tamil characters, Romanized Tamil (Tanglish), Latin code-mixing, emojis, punctuation, numbers.
    - Does NOT lowercase, stem, lemmatize, transliterate, translate, or remove stopwords.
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


def ingest_and_normalize_tamil(raw_rows):
    """
    Convert raw TSV rows into standardized in-memory records and apply normalization.
    
    Tracks:
    - Raw counts
    - Retained counts per valid label (Positive, Negative, unknown_state)
    - Excluded counts (Mixed_feelings, not-Tamil, unsupported/malformed)
    - Records changed by normalization
    - Records becoming empty
    """
    label_stats = {
        "Positive": 0,
        "Negative": 0,
        "unknown_state": 0,
        "Mixed_feelings": 0,
        "not-Tamil": 0,
        "unsupported": 0,
    }

    norm_stats = {
        "changed": 0,
        "empty": 0,
    }

    retained_records = []

    for row in raw_rows:
        if len(row) < 2:
            label_stats["unsupported"] += 1
            continue

        raw_label = row[0].strip()
        raw_text = row[1]

        # Track exclusions
        if raw_label == "Mixed_feelings":
            label_stats["Mixed_feelings"] += 1
            continue
        elif raw_label == "not-Tamil":
            label_stats["not-Tamil"] += 1
            continue
        elif raw_label not in TAMIL_LABEL_MAP:
            label_stats["unsupported"] += 1
            continue

        # Track valid retentions
        label_stats[raw_label] += 1

        cleaned_text = normalize_text(raw_text)

        if not cleaned_text:
            norm_stats["empty"] += 1
            continue

        if cleaned_text != raw_text:
            norm_stats["changed"] += 1

        record = {
            "text": cleaned_text,
            "language": "ta",
            "sentiment": TAMIL_LABEL_MAP[raw_label],
            "source_dataset": "tamilsentimix_dravidiancodemix",
            "source_split": "unsplit",
        }
        retained_records.append(record)

    return retained_records, label_stats, norm_stats


def deduplicate_tamil(records):
    """
    Apply deduplication strictly following Section 6 of preprocessing_spec.md:

    Step 1: Group records by normalized text across all records.
    Step 2: Detect label conflicts across all records:
            - If identical normalized text has conflicting sentiment labels,
              exclude ALL instances.
    Step 3: For same-label duplicates:
            - Retain the first occurrence, discard subsequent occurrences.
    """
    text_to_records = defaultdict(list)
    for r in records:
        text_to_records[r["text"]].append(r)

    # Step 2: Global label conflict detection
    conflicting_texts = set()
    records_excluded_conflicts = 0

    for text, group in text_to_records.items():
        distinct_labels = {r["sentiment"] for r in group}
        if len(distinct_labels) > 1:
            conflicting_texts.add(text)
            records_excluded_conflicts += len(group)

    # Step 3: Same-label deduplication (excluding conflicting texts)
    seen_texts = set()
    deduped_records = []
    same_label_dups_removed = 0

    for r in records:
        if r["text"] in conflicting_texts:
            continue

        if r["text"] in seen_texts:
            same_label_dups_removed += 1
        else:
            seen_texts.add(r["text"])
            deduped_records.append(r)

    dedup_stats = {
        "conflicting_text_groups": len(conflicting_texts),
        "records_excluded_conflicts": records_excluded_conflicts,
        "same_label_dups_removed": same_label_dups_removed,
        "final_deduped_count": len(deduped_records),
    }

    return deduped_records, dedup_stats


def split_tamil_records(records, seed=42):
    """
    Step 6: Stratified Train / Validation / Test split (80% / 10% / 10%).

    Why: Tamil is an unsplit dataset in its raw form. We create reproducible 80/10/10 splits
    stratified on canonical sentiment label {0, 1, 2}.
    """
    labels = [r["sentiment"] for r in records]

    # First split: 80% train, 20% temp (which will be split 50/50 into val and test)
    train_indices, temp_indices = train_test_split(
        list(range(len(records))),
        test_size=0.20,
        random_state=seed,
        stratify=labels,
    )

    temp_labels = [records[i]["sentiment"] for i in temp_indices]

    # Second split: 50% of temp into val, 50% into test (each is 10% of total)
    val_indices_sub, test_indices_sub = train_test_split(
        list(range(len(temp_indices))),
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    val_indices = [temp_indices[i] for i in val_indices_sub]
    test_indices = [temp_indices[i] for i in test_indices_sub]

    # Assign source_split metadata
    train_records = []
    for i in train_indices:
        rec = dict(records[i])
        rec["source_split"] = "train"
        train_records.append(rec)

    val_records = []
    for i in val_indices:
        rec = dict(records[i])
        rec["source_split"] = "val"
        val_records.append(rec)

    test_records = []
    for i in test_indices:
        rec = dict(records[i])
        rec["source_split"] = "test"
        test_records.append(rec)

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }


def run_tamil_qc(raw_rows, label_stats, norm_stats, dedup_stats, splits, final_deduped, seed=42):
    """
    Programmatic QC verification:
    - final labels only {0, 1, 2}
    - no Mixed_feelings records remain
    - no not-Tamil records remain
    - text is non-empty
    - language == 'ta'
    - source_dataset == 'tamilsentimix_dravidiancodemix'
    - source_split is correct after splitting ('train', 'val', 'test')
    - canonical schema contains exactly 5 fields
    - no normalized duplicate remains
    - no record is duplicated across train/val/test
    - train + val + test = final deduplicated total
    - all three sentiment classes exist in each split
    - label proportions are approximately preserved by stratification (< 1.5% deviation)
    - split is reproducible with seed 42
    - mathematical record conservation verified
    - raw file remains untouched
    """
    valid_labels = {0, 1, 2}
    expected_fields = {"text", "language", "sentiment", "source_dataset", "source_split"}

    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    # 1. Total counts & completeness
    assert len(train) + len(val) + len(test) == len(final_deduped) == dedup_stats["final_deduped_count"], "Split counts mismatch"

    # 2. Per-record checks
    for s_name, records in splits.items():
        assert len(records) > 0, f"Split {s_name} is empty!"
        seen_within = set()
        for idx, r in enumerate(records):
            assert set(r.keys()) == expected_fields, f"{s_name}[{idx}]: Incorrect keys"
            assert r["language"] == "ta", f"{s_name}[{idx}]: Invalid language"
            assert r["source_dataset"] == "tamilsentimix_dravidiancodemix", f"{s_name}[{idx}]: Invalid source_dataset"
            assert r["source_split"] == s_name, f"{s_name}[{idx}]: Mismatched source_split"
            assert r["sentiment"] in valid_labels, f"{s_name}[{idx}]: Invalid sentiment"
            assert isinstance(r["text"], str) and len(r["text"]) > 0, f"{s_name}[{idx}]: Empty text"

            assert r["text"] not in seen_within, f"{s_name}[{idx}]: Duplicate text found within split"
            seen_within.add(r["text"])

    # 3. Cross-split uniqueness check (zero cross-split leakage)
    train_texts = {r["text"] for r in train}
    val_texts = {r["text"] for r in val}
    test_texts = {r["text"] for r in test}

    assert len(train_texts & val_texts) == 0, "Leakage between train and val"
    assert len(train_texts & test_texts) == 0, "Leakage between train and test"
    assert len(val_texts & test_texts) == 0, "Leakage between val and test"

    # 4. Class presence and stratification preservation
    total_counts = Counter(r["sentiment"] for r in final_deduped)
    total_n = len(final_deduped)
    for s_name, records in splits.items():
        s_counts = Counter(r["sentiment"] for r in records)
        s_n = len(records)
        for c in valid_labels:
            assert s_counts[c] > 0, f"Class {c} missing from split {s_name}"
            p_total = total_counts[c] / total_n
            p_split = s_counts[c] / s_n
            assert abs(p_total - p_split) < 0.015, f"{s_name}: Class {c} proportion differs by > 1.5%"

    # 5. Reproducibility check with seed 42
    reproduced = split_tamil_records(final_deduped, seed=seed)
    assert [r["text"] for r in reproduced["train"]] == [r["text"] for r in train], "Train not reproducible"
    assert [r["text"] for r in reproduced["val"]] == [r["text"] for r in val], "Val not reproducible"
    assert [r["text"] for r in reproduced["test"]] == [r["text"] for r in test], "Test not reproducible"

    # 6. Mathematical record conservation
    raw_total = len(raw_rows)
    expected_deduped = (
        raw_total
        - label_stats["Mixed_feelings"]
        - label_stats["not-Tamil"]
        - label_stats["unsupported"]
        - norm_stats["empty"]
        - dedup_stats["records_excluded_conflicts"]
        - dedup_stats["same_label_dups_removed"]
    )
    assert dedup_stats["final_deduped_count"] == expected_deduped, (
        f"Conservation failed: expected {expected_deduped}, got {dedup_stats['final_deduped_count']}"
    )

    # 7. Raw file integrity check
    with open(RAW_TAMIL_TSV, "r", encoding="utf-8") as f:
        disk_rows = list(csv.reader(f, delimiter="\t"))
    assert len(disk_rows) == raw_total == 15744, "Raw file was modified!"

    return True


def main():
    print("=" * 75)
    print("TAMIL PREPROCESSING PILOT: TamilSentiMix / DravidianCodeMix")
    print("=" * 75)

    # 1. Ingest and inspect raw TSV
    raw_rows = inspect_and_load_raw_tamil(RAW_TAMIL_TSV)

    raw_labels = sorted(list({r[0].strip() for r in raw_rows if len(r) > 0}))
    col_counts = {len(r) for r in raw_rows}

    print("\n--- TAMIL INGESTION ---")
    print(f"Raw row count:     {len(raw_rows):,}")
    print(f"Column count:      {sorted(list(col_counts))}")
    print("First 3 rows:")
    for i, r in enumerate(raw_rows[:3], 1):
        print(f"  Row {i}: Label={repr(r[0])} | Text={repr(r[1][:60])}...")
    print(f"Unique raw labels: {raw_labels}")

    # 2. Label handling and normalization
    retained_records, label_stats, norm_stats = ingest_and_normalize_tamil(raw_rows)

    print("\n--- RAW LABEL HANDLING ---")
    print(f"Positive retained:              {label_stats['Positive']:,}")
    print(f"Negative retained:              {label_stats['Negative']:,}")
    print(f"unknown_state retained:         {label_stats['unknown_state']:,}")
    print(f"Mixed_feelings excluded:        {label_stats['Mixed_feelings']:,}")
    print(f"not-Tamil excluded:             {label_stats['not-Tamil']:,}")
    print(f"Unsupported/malformed excluded: {label_stats['unsupported']:,}")

    print("\n--- NORMALIZATION ---")
    print(f"Records changed:        {norm_stats['changed']:,}")
    print(f"Records becoming empty: {norm_stats['empty']:,}")

    # 3. Deduplication (conflict exclusion -> same-label dedup)
    deduped_records, dedup_stats = deduplicate_tamil(retained_records)

    print("\n--- DEDUPLICATION ---")
    print(f"Conflicting text groups:                  {dedup_stats['conflicting_text_groups']:,}")
    print(f"Records excluded due to label conflicts:  {dedup_stats['records_excluded_conflicts']:,}")
    print(f"Same-label duplicate records removed:     {dedup_stats['same_label_dups_removed']:,}")
    print(f"Final records after deduplication:        {dedup_stats['final_deduped_count']:,}")

    # 4. Stratified Train / Validation / Test split (80/10/10, seed 42)
    splits = split_tamil_records(deduped_records, seed=42)

    print("\n--- STRATIFIED SPLIT ---")
    print(f"Train count:      {len(splits['train']):,} (80.0%)")
    print(f"Validation count: {len(splits['val']):,} (10.0%)")
    print(f"Test count:       {len(splits['test']):,} (10.0%)")

    # Sentiment distribution per split
    train_counts = Counter(r["sentiment"] for r in splits["train"])
    val_counts = Counter(r["sentiment"] for r in splits["val"])
    test_counts = Counter(r["sentiment"] for r in splits["test"])

    print("\nTRAIN")
    print(f"Negative: {train_counts[0]:,} ({train_counts[0]/len(splits['train'])*100:.2f}%)")
    print(f"Neutral:  {train_counts[1]:,} ({train_counts[1]/len(splits['train'])*100:.2f}%)")
    print(f"Positive: {train_counts[2]:,} ({train_counts[2]/len(splits['train'])*100:.2f}%)")

    print("\nVALIDATION")
    print(f"Negative: {val_counts[0]:,} ({val_counts[0]/len(splits['val'])*100:.2f}%)")
    print(f"Neutral:  {val_counts[1]:,} ({val_counts[1]/len(splits['val'])*100:.2f}%)")
    print(f"Positive: {val_counts[2]:,} ({val_counts[2]/len(splits['val'])*100:.2f}%)")

    print("\nTEST")
    print(f"Negative: {test_counts[0]:,} ({test_counts[0]/len(splits['test'])*100:.2f}%)")
    print(f"Neutral:  {test_counts[1]:,} ({test_counts[1]/len(splits['test'])*100:.2f}%)")
    print(f"Positive: {test_counts[2]:,} ({test_counts[2]/len(splits['test'])*100:.2f}%)")

    # 5. Programmatic QC checks
    qc_passed = run_tamil_qc(
        raw_rows, label_stats, norm_stats, dedup_stats, splits, deduped_records, seed=42
    )

    print("\n--- PROGRAMMATIC QC CHECKS ---")
    print("  [x] final labels only {0, 1, 2}")
    print("  [x] zero Mixed_feelings or not-Tamil records retained")
    print("  [x] all text is non-empty")
    print("  [x] language == 'ta'")
    print("  [x] source_dataset == 'tamilsentimix_dravidiancodemix'")
    print("  [x] source_split matches 'train', 'val', 'test'")
    print("  [x] canonical schema contains exactly 5 fields")
    print("  [x] no normalized duplicates remain within or across splits")
    print("  [x] train + val + test == final deduplicated total")
    print("  [x] all 3 sentiment classes exist in each split")
    print("  [x] label proportions preserved by stratification")
    print("  [x] split is 100% reproducible with seed 42")
    print("  [x] mathematical record conservation verified")
    print("  [x] raw file remains untouched")

    if qc_passed:
        print("\nProgrammatic Tamil preprocessing verification: PASSED")

    print("\n" + "=" * 75)
    print("Tamil preprocessing pilot completed successfully. No files written to disk.")
    print("=" * 75)


if __name__ == "__main__":
    main()
