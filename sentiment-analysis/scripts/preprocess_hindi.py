"""
preprocess_hindi.py — In-Memory Ingestion, Canonical Mapping, Safe Normalization,
Deduplication, and Stratified Splitting for Hindi Dataset.

Part of Member 4 — Sentiment Analysis (Project VOCX AI).

This script performs:
1. Ingestion of raw Hindi XML dataset (IIT Patna Product Reviews).
2. Extraction of sentence ID, text, and polarity.
3. Canonical label mapping (0=Negative, 1=Neutral, 2=Positive).
4. Exclusion of 'conflict' annotations and malformed records.
5. In-memory standardized record generation (text, language, sentiment, source_dataset, source_split).
6. Safe conservative text normalization following Section 5 of preprocessing_spec.md:
   - Unicode NFC normalization
   - Strip leading/trailing whitespace
   - Collapse repeated internal whitespace and newlines to a single space
   - Replace URLs matching https?://... or www.... with [URL]
   - Decode HTML entities
   - Remove residual HTML tags
   - Preserve emojis, punctuation, numbers, Indic characters, and code-mixing
   - Exclude any records that become empty after normalization
7. Deduplication following Section 6 of preprocessing_spec.md:
   - Group records by normalized text
   - FIRST detect label conflicts (identical text with different labels) -> exclude ALL instances
   - For same-label duplicates (identical text with same label) -> keep exactly one, discard rest
8. Stratified train/validation/test split following Section 7 of preprocessing_spec.md:
   - 80% Train, 10% Validation, 10% Test
   - Stratified by canonical sentiment label to preserve class proportions
   - Reproducible with random seed = 42
   - Sets source_split to 'train', 'val', 'test'
9. Comprehensive programmatic quality control verification across all splits.

NOTE: All operations remain in-memory. No processed files are written to disk yet.
"""

import html
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from sklearn.model_selection import train_test_split


# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Project paths (resolved relative to script location for portability)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RAW_HINDI_XML = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "hindi"
    / "extracted"
    / "ReviewSentimentDataset-SentenceClassification"
    / "ReviewSentimentDataset-SentenceClassification.xml"
)

# Approved canonical label mapping for Hindi (IIT Patna)
# Standard 3-class mapping: 0=Negative, 1=Neutral, 2=Positive
HINDI_LABEL_MAP = {
    "positive": 2,
    "neutral": 1,
    "negative": 0,
}

# Pre-compiled regular expressions for safe text normalization
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def load_raw_hindi_xml(xml_path: Path):
    """
    Step 1 & 2: Load the raw XML file and extract raw fields.
    
    Why: The IIT Patna dataset is distributed as an XML file with <sentence> elements.
    Each sentence contains an 'id' attribute, a 'polarity' attribute, and a <text> child.
    """
    if not xml_path.exists():
        raise FileNotFoundError(f"Raw Hindi XML file not found at: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    raw_records = []
    for sentence in root.findall("sentence"):
        s_id = sentence.attrib.get("id")
        polarity = sentence.attrib.get("polarity")
        t_elem = sentence.find("text")
        text = t_elem.text if t_elem is not None else None

        raw_records.append({
            "id": s_id,
            "raw_polarity": polarity,
            "raw_text": text,
        })

    return raw_records


def standardize_hindi_records(raw_records):
    """
    Step 3, 4, 5 & 6: Filter invalid records and map to canonical schema.
    
    Why:
    - Records marked with polarity 'conflict' have mixed/ambiguous sentiment and must be excluded.
    - Any missing or empty text cannot be used for sentiment modeling and must be excluded.
    - Valid records are mapped to standard integer labels (0, 1, 2) and enriched with
      provenance metadata (language='hi', source_dataset='iitp_product_reviews', source_split='unsplit').
    """
    standardized_records = []
    conflict_count = 0
    malformed_count = 0

    for rec in raw_records:
        raw_polarity = rec["raw_polarity"]
        raw_text = rec["raw_text"]

        # Check for malformed or empty text/polarity
        if raw_text is None or not raw_text.strip() or raw_polarity is None:
            malformed_count += 1
            continue

        raw_polarity_clean = raw_polarity.strip().lower()

        # Check for ambiguous 'conflict' label
        if raw_polarity_clean == "conflict":
            conflict_count += 1
            continue

        # Check if polarity is one of our three recognized classes
        if raw_polarity_clean not in HINDI_LABEL_MAP:
            malformed_count += 1
            continue

        # Map to canonical schema
        canonical_record = {
            "text": raw_text,
            "language": "hi",
            "sentiment": HINDI_LABEL_MAP[raw_polarity_clean],
            "source_dataset": "iitp_product_reviews",
            "source_split": "unsplit",
        }
        standardized_records.append(canonical_record)

    stats = {
        "raw_count": len(raw_records),
        "conflict_count": conflict_count,
        "malformed_count": malformed_count,
        "usable_count": len(standardized_records),
    }

    return standardized_records, stats


def normalize_text(text: str) -> str:
    """
    Apply conservative, safe text normalization to a single string.

    Rules from Section 5 of preprocessing_spec.md:
    1. Decode HTML entities (&amp; -> &, &quot; -> ", etc.).
    2. Strip residual HTML tags (<br>, </p>, etc.).
    3. Replace URLs (https?://... or www....) with [URL].
    4. Unicode NFC normalization (ensures consistent codepoints for Indic Devanagari script).
    5. Collapse repeated whitespace and replace newlines/carriage returns with a single space.
    6. Strip leading and trailing whitespace.

    Preserves:
    - Emojis, punctuation, numbers, Indic characters, and Latin code-mixed words.
    - Does NOT lowercase, stem, lemmatize, transliterate, or remove stopwords.
    """
    if not text:
        return ""

    # Step 1: Decode HTML entities
    text = html.unescape(text)

    # Step 2: Strip residual HTML tags
    text = HTML_TAG_PATTERN.sub(" ", text)

    # Step 3: Replace URLs with token [URL]
    text = URL_PATTERN.sub("[URL]", text)

    # Step 4: Unicode NFC normalization (canonical composition)
    text = unicodedata.normalize("NFC", text)

    # Step 5: Collapse all whitespace runs (newlines, tabs, multiple spaces) into a single space
    text = WHITESPACE_PATTERN.sub(" ", text)

    # Step 6: Strip leading and trailing whitespace
    text = text.strip()

    return text


def apply_normalization(records):
    """
    Apply normalize_text to all records in memory.
    
    Tracks:
    - Records before normalization
    - Records that became empty after normalization (excluded)
    - Records where text content changed
    - Examples of changed and unchanged texts
    """
    normalized_records = []
    became_empty_count = 0
    changed_count = 0
    changed_examples = []
    unchanged_examples = []

    for r in records:
        original_text = r["text"]
        cleaned_text = normalize_text(original_text)

        # Exclude records that become empty after cleaning
        if not cleaned_text:
            became_empty_count += 1
            continue

        is_changed = (cleaned_text != original_text)
        if is_changed:
            changed_count += 1
            if len(changed_examples) < 5:
                changed_examples.append({
                    "before": original_text,
                    "after": cleaned_text,
                    "sentiment": r["sentiment"],
                })
        else:
            if len(unchanged_examples) < 5:
                unchanged_examples.append({
                    "text": original_text,
                    "sentiment": r["sentiment"],
                })

        new_rec = dict(r)
        new_rec["text"] = cleaned_text
        normalized_records.append(new_rec)

    stats = {
        "before_count": len(records),
        "became_empty_count": became_empty_count,
        "after_count": len(normalized_records),
        "changed_count": changed_count,
    }

    return normalized_records, stats, changed_examples, unchanged_examples


def deduplicate_hindi_records(records):
    """
    Apply deduplication to normalized records in memory.

    Follows Section 6 of preprocessing_spec.md:
    1. Group records by normalized text across all records.
    2. FIRST detect label conflicts:
       - If identical normalized text appears with different sentiment labels,
         exclude ALL instances of that text and log the conflict.
       - Do not arbitrarily choose one label.
    3. For groups with identical text and the SAME sentiment label:
       - Keep exactly one record (first occurrence).
       - Discard subsequent duplicates and log counts.
    4. Hindi is a single unsplit dataset, so no cross-split priority resolution applies.
    """
    text_groups = defaultdict(list)
    for r in records:
        text_groups[r["text"]].append(r)

    deduped_records = []
    conflict_groups_count = 0
    conflict_records_count = 0
    same_label_dups_removed = 0
    duplicate_examples = []

    for text, group in text_groups.items():
        distinct_labels = {r["sentiment"] for r in group}

        # Step A: Check for label conflict
        if len(distinct_labels) > 1:
            conflict_groups_count += 1
            conflict_records_count += len(group)
            if len(duplicate_examples) < 5:
                duplicate_examples.append({
                    "type": "LABEL CONFLICT (EXCLUDED ALL)",
                    "text": text,
                    "count": len(group),
                    "labels": sorted(list(distinct_labels)),
                })
            # Exclude all conflicting records
            continue

        # Step B: Check for same-label duplicate
        if len(group) > 1:
            same_label_dups_removed += (len(group) - 1)
            if len(duplicate_examples) < 5:
                duplicate_examples.append({
                    "type": "SAME-LABEL DUPLICATE (KEPT 1)",
                    "text": text,
                    "count": len(group),
                    "labels": sorted(list(distinct_labels)),
                })
            # Retain exactly one copy
            deduped_records.append(group[0])
        else:
            # Single unique record
            deduped_records.append(group[0])

    stats = {
        "before_count": len(records),
        "conflict_groups": conflict_groups_count,
        "conflict_records_excluded": conflict_records_count,
        "same_label_dups_removed": same_label_dups_removed,
        "final_count": len(deduped_records),
    }

    return deduped_records, stats, duplicate_examples


def split_hindi_records(records, seed=42):
    """
    Step 8: Stratified Train / Validation / Test split (80% / 10% / 10%).

    Why: Hindi is an unsplit dataset in its raw form. To evaluate models fairly,
    we create reproducible 80/10/10 splits stratified by the canonical sentiment label
    so class balance is preserved identically across train, val, and test.

    Returns a dict with keys: 'train', 'val', 'test'.
    Each split's records have their 'source_split' field updated accordingly.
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


def verify_split(original_records, splits, seed=42):
    """
    Programmatic QC verification for stratified splitting:
    1. Total count check (train + val + test == original count == 5,220).
    2. No record lost or duplicated during splitting.
    3. Every split contains only labels in {0, 1, 2}.
    4. Every record has non-empty text.
    5. Language remains 'hi'.
    6. source_dataset remains 'iitp_product_reviews'.
    7. source_split correctly matches 'train', 'val', 'test'.
    8. No cross-split leakage (same normalized text does not appear across splits).
    9. Class proportions approximately preserved across all three splits (< 1.5% deviation).
    10. Split is 100% reproducible with seed 42.
    """
    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    # 1. Total counts
    assert len(train) + len(val) + len(test) == len(original_records) == 5220, "Total counts mismatch"
    assert len(train) == 4176, f"Expected 4176 train records, got {len(train)}"
    assert len(val) == 522, f"Expected 522 val records, got {len(val)}"
    assert len(test) == 522, f"Expected 522 test records, got {len(test)}"

    # 2. Record uniqueness and completeness
    all_split_texts = [r["text"] for r in train] + [r["text"] for r in val] + [r["text"] for r in test]
    assert len(all_split_texts) == len(set(all_split_texts)), "Duplicate records detected across splits"
    assert set(all_split_texts) == {r["text"] for r in original_records}, "Split records do not match original records"

    # 3, 4, 5, 6, 7. Per-record invariant checks
    valid_sentiments = {0, 1, 2}
    for name, split_records in [("train", train), ("val", val), ("test", test)]:
        for idx, r in enumerate(split_records):
            assert r["sentiment"] in valid_sentiments, f"{name}[{idx}]: Invalid sentiment {r['sentiment']}"
            assert isinstance(r["text"], str) and len(r["text"]) > 0, f"{name}[{idx}]: Empty text"
            assert r["language"] == "hi", f"{name}[{idx}]: Invalid language '{r['language']}'"
            assert r["source_dataset"] == "iitp_product_reviews", f"{name}[{idx}]: Invalid source_dataset '{r['source_dataset']}'"
            assert r["source_split"] == name, f"{name}[{idx}]: Mismatched source_split '{r['source_split']}' (expected '{name}')"

    # 8. Cross-split leakage check
    train_texts = {r["text"] for r in train}
    val_texts = {r["text"] for r in val}
    test_texts = {r["text"] for r in test}
    assert len(train_texts & val_texts) == 0, "Leakage detected between train and val"
    assert len(train_texts & test_texts) == 0, "Leakage detected between train and test"
    assert len(val_texts & test_texts) == 0, "Leakage detected between val and test"

    # 9. Stratification proportion preservation (< 1.5% deviation from baseline)
    total_counts = Counter(r["sentiment"] for r in original_records)
    total_n = len(original_records)
    for name, split_records in [("train", train), ("val", val), ("test", test)]:
        split_counts = Counter(r["sentiment"] for r in split_records)
        split_n = len(split_records)
        for c in valid_sentiments:
            p_total = total_counts[c] / total_n
            p_split = split_counts[c] / split_n
            assert abs(p_total - p_split) < 0.015, f"{name}: Class {c} proportion {p_split:.4f} differs from overall {p_total:.4f}"

    # 10. Reproducibility check with seed 42
    reproduced_splits = split_hindi_records(original_records, seed=seed)
    assert [r["text"] for r in reproduced_splits["train"]] == [r["text"] for r in train], "Train split not reproducible with seed 42"
    assert [r["text"] for r in reproduced_splits["val"]] == [r["text"] for r in val], "Val split not reproducible with seed 42"
    assert [r["text"] for r in reproduced_splits["test"]] == [r["text"] for r in test], "Test split not reproducible with seed 42"

    return True


def main():
    print("=" * 75)
    print("HINDI PREPROCESSING PILOT: FULL IN-MEMORY PIPELINE WITH STRATIFIED SPLIT")
    print("=" * 75)
    print(f"Reading raw file: {RAW_HINDI_XML}")

    # 1. Load raw XML records
    raw_records = load_raw_hindi_xml(RAW_HINDI_XML)

    # 2. Standardize records & apply label mapping
    records, ingest_stats = standardize_hindi_records(raw_records)

    print("\n--- STAGE 1: INGESTION SUMMARY ---")
    print(f"Raw record count:                {ingest_stats['raw_count']}")
    print(f"Excluded conflict count:          {ingest_stats['conflict_count']}")
    print(f"Excluded malformed/empty count:   {ingest_stats['malformed_count']}")
    print(f"Usable records before norm:      {ingest_stats['usable_count']}")

    # 3. Apply safe text normalization
    norm_records, norm_stats, changed_examples, unchanged_examples = apply_normalization(records)

    print("\n--- STAGE 2: NORMALIZATION SUMMARY ---")
    print(f"Usable records before norm:      {norm_stats['before_count']}")
    print(f"Records became empty (excluded): {norm_stats['became_empty_count']}")
    print(f"Usable records after norm:       {norm_stats['after_count']}")
    print(f"Texts with content changed:      {norm_stats['changed_count']}")

    # 4. Apply deduplication
    deduped_records, dedup_stats, dup_examples = deduplicate_hindi_records(norm_records)

    print("\n--- STAGE 3: DEDUPLICATION SUMMARY ---")
    print(f"Records before deduplication:            {dedup_stats['before_count']}")
    print(f"Conflicting duplicate groups:            {dedup_stats['conflict_groups']}")
    print(f"Records excluded due to label conflicts: {dedup_stats['conflict_records_excluded']}")
    print(f"Same-label duplicate records removed:    {dedup_stats['same_label_dups_removed']}")
    print(f"Final records after deduplication:       {dedup_stats['final_count']}")

    # 5. Stratified train/val/test split (80/10/10, seed 42)
    splits = split_hindi_records(deduped_records, seed=42)

    print("\n--- STAGE 4: HINDI STRATIFIED SPLIT ---")
    print(f"Total records before split: {len(deduped_records):,}")
    print(f"Train count:                {len(splits['train']):,} (80.0%)")
    print(f"Validation count:           {len(splits['val']):,} (10.0%)")
    print(f"Test count:                 {len(splits['test']):,} (10.0%)")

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

    # 6. Programmatic quality control verification
    qc_passed = verify_split(deduped_records, splits, seed=42)
    print("\n--- PROGRAMMATIC QC CHECKS ---")
    print("  [x] train + validation + test counts = 5,220")
    print("  [x] no record is lost or duplicated during splitting")
    print("  [x] every split contains only labels {0, 1, 2}")
    print("  [x] every record has non-empty text")
    print("  [x] language remains 'hi'")
    print("  [x] source_dataset remains 'iitp_product_reviews'")
    print("  [x] source_split correctly matches train / val / test")
    print("  [x] label proportions are strictly preserved across all three splits")
    print("  [x] zero cross-split text leakage between train, val, and test")
    print("  [x] split is 100% reproducible with seed 42")

    if qc_passed:
        print("\nProgrammatic split verification: PASSED")

    # 7. Final summary of records per sentiment class per split
    print("\n--- FINAL RECORD COUNTS PER CLASS PER SPLIT ---")
    print(f"{'Split':<12} | {'Negative (0)':<14} | {'Neutral (1)':<14} | {'Positive (2)':<14} | {'Total':<8}")
    print("-" * 72)
    print(f"{'Train':<12} | {train_counts[0]:<14} | {train_counts[1]:<14} | {train_counts[2]:<14} | {len(splits['train']):<8}")
    print(f"{'Validation':<12} | {val_counts[0]:<14} | {val_counts[1]:<14} | {val_counts[2]:<14} | {len(splits['val']):<8}")
    print(f"{'Test':<12} | {test_counts[0]:<14} | {test_counts[1]:<14} | {test_counts[2]:<14} | {len(splits['test']):<8}")
    print("-" * 72)
    total_neg = train_counts[0] + val_counts[0] + test_counts[0]
    total_neu = train_counts[1] + val_counts[1] + test_counts[1]
    total_pos = train_counts[2] + val_counts[2] + test_counts[2]
    total_all = len(splits['train']) + len(splits['val']) + len(splits['test'])
    print(f"{'Total':<12} | {total_neg:<14} | {total_neu:<14} | {total_pos:<14} | {total_all:<8}")

    print("\n" + "=" * 75)
    print("Hindi stratified splitting completed successfully. No files written to disk.")
    print("=" * 75)


if __name__ == "__main__":
    main()
