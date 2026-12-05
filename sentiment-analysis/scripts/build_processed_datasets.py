"""
build_processed_datasets.py — Execute Approved Multilingual Preprocessing Pipeline

Part of Member 4 — Sentiment Analysis (Project VOCX AI).
Executes the approved multilingual preprocessing pipelines for all six languages:
Hindi, Marathi, Bengali, Telugu, Tamil, and English.

Saves verified processed splits to:
  data/processed/per_language/
  data/processed/combined/
  data/processed/logs/

Performs mandatory Quality Control (QC):
  - Row counts before and after every major stage
  - Strict canonical schema: text, language, sentiment, source_dataset, source_split
  - Sentiment in {0, 1, 2}
  - No empty or whitespace-only text
  - Zero cross-split leakage (train vs val vs test)
  - Raw file integrity verification (SHA-256 before & after)
  - Full reproducibility with seed 42
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set, Tuple

# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd

# Ensure scripts directory is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Import individual preprocessing modules
import preprocess_bengali
import preprocess_english
import preprocess_hindi
import preprocess_marathi
import preprocess_tamil
import preprocess_telugu

# Directory Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PER_LANG_DIR = PROCESSED_DIR / "per_language"
COMBINED_DIR = PROCESSED_DIR / "combined"
LOGS_DIR = PROCESSED_DIR / "logs"

LANG_INFO = {
    "hi": {"name": "hindi", "label": "Hindi", "dataset": "iitp_product_reviews"},
    "mr": {"name": "marathi", "label": "Marathi", "dataset": "l3cube_mahasent_md"},
    "bn": {"name": "bengali", "label": "Bengali", "dataset": "sentnob"},
    "te": {"name": "telugu", "label": "Telugu", "dataset": "tel_nlp_telugu_sentiment"},
    "ta": {"name": "tamil", "label": "Tamil", "dataset": "tamilsentimix_dravidiancodemix"},
    "en": {"name": "english", "label": "English", "dataset": "yelp_review_full"},
}

CANONICAL_COLUMNS = ["text", "language", "sentiment", "source_dataset", "source_split"]

EXPECTED_COUNTS = {
    "hi": {"train": 4_176, "val": 522, "test": 522, "total": 5_220},
    "mr": {"train": 47_647, "val": 5_967, "test": 6_734, "total": 60_348},
    "bn": {"train": 10_415, "val": 1_475, "test": 1_526, "total": 13_416},
    "te": {"train": 24_457, "val": 3_502, "test": 7_011, "total": 34_970},
    "ta": {"train": 10_640, "val": 1_330, "test": 1_331, "total": 13_301},
    "en": {"train": 584_978, "val": 64_998, "test": 50_000, "total": 699_976},
}


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_raw_file_hashes() -> Dict[str, str]:
    """Compute and return SHA-256 hashes of all raw data files."""
    hashes = {}
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            rel_path = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
            hashes[rel_path] = compute_sha256(p)
    return hashes


def execute_pipeline_in_memory() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Run all six preprocessing pipelines in-memory using existing verified logic.
    Returns: {lang: {'train': [...], 'val': [...], 'test': [...]}}
    """
    splits_by_lang: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    # 1. Hindi (IIT Patna)
    print("\n[1/6] Running Hindi Pipeline...")
    raw_hindi = preprocess_hindi.load_raw_hindi_xml(preprocess_hindi.RAW_HINDI_XML)
    hindi_std, _ = preprocess_hindi.standardize_hindi_records(raw_hindi)
    hindi_norm, _, _, _ = preprocess_hindi.apply_normalization(hindi_std)
    hindi_deduped, _, _ = preprocess_hindi.deduplicate_hindi_records(hindi_norm)
    splits_by_lang["hi"] = preprocess_hindi.split_hindi_records(hindi_deduped, seed=42)
    print(f"      Hindi finished: {len(splits_by_lang['hi']['train']):,} train, {len(splits_by_lang['hi']['val']):,} val, {len(splits_by_lang['hi']['test']):,} test")

    # 2. Marathi (L3Cube-MahaSent)
    print("\n[2/6] Running Marathi Pipeline...")
    raw_marathi = preprocess_marathi.load_raw_marathi_splits()
    marathi_norm, _ = preprocess_marathi.ingest_and_normalize(raw_marathi)
    splits_by_lang["mr"], _ = preprocess_marathi.deduplicate_marathi(marathi_norm)
    print(f"      Marathi finished: {len(splits_by_lang['mr']['train']):,} train, {len(splits_by_lang['mr']['val']):,} val, {len(splits_by_lang['mr']['test']):,} test")

    # 3. Bengali (SentNoB)
    print("\n[3/6] Running Bengali Pipeline...")
    raw_bengali = preprocess_bengali.load_raw_bengali_splits()
    bengali_norm, _ = preprocess_bengali.ingest_and_normalize(raw_bengali)
    splits_by_lang["bn"], _ = preprocess_bengali.deduplicate_bengali(bengali_norm)
    print(f"      Bengali finished: {len(splits_by_lang['bn']['train']):,} train, {len(splits_by_lang['bn']['val']):,} val, {len(splits_by_lang['bn']['test']):,} test")

    # 4. Telugu (TEL-NLP)
    print("\n[4/6] Running Telugu Pipeline...")
    raw_telugu = preprocess_telugu.load_raw_telugu_splits()
    telugu_norm, _ = preprocess_telugu.ingest_and_normalize(raw_telugu)
    splits_by_lang["te"], _ = preprocess_telugu.deduplicate_telugu(telugu_norm)
    print(f"      Telugu finished: {len(splits_by_lang['te']['train']):,} train, {len(splits_by_lang['te']['val']):,} val, {len(splits_by_lang['te']['test']):,} test")

    # 5. Tamil (TamilSentiMix)
    print("\n[5/6] Running Tamil Pipeline...")
    raw_tamil = preprocess_tamil.inspect_and_load_raw_tamil(preprocess_tamil.RAW_TAMIL_TSV)
    tamil_norm, _, _ = preprocess_tamil.ingest_and_normalize_tamil(raw_tamil)
    tamil_deduped, _ = preprocess_tamil.deduplicate_tamil(tamil_norm)
    splits_by_lang["ta"] = preprocess_tamil.split_tamil_records(tamil_deduped, seed=42)
    print(f"      Tamil finished: {len(splits_by_lang['ta']['train']):,} train, {len(splits_by_lang['ta']['val']):,} val, {len(splits_by_lang['ta']['test']):,} test")

    # 6. English (Yelp)
    print("\n[6/6] Running English Pipeline (normalizing ~700k records)...")
    raw_english = preprocess_english.inspect_and_load_raw_english()
    english_norm, _ = preprocess_english.ingest_and_normalize_english(raw_english)
    english_train_pool, english_test, _ = preprocess_english.deduplicate_english(english_norm)
    splits_by_lang["en"] = preprocess_english.create_validation_split(english_train_pool, english_test, seed=42)
    print(f"      English finished: {len(splits_by_lang['en']['train']):,} train, {len(splits_by_lang['en']['val']):,} val, {len(splits_by_lang['en']['test']):,} test")

    return splits_by_lang


def write_processed_datasets(
    splits_by_lang: Dict[str, Dict[str, List[Dict[str, Any]]]]
) -> List[Path]:
    """
    Write per-language and combined CSV datasets with UTF-8 encoding.
    Also writes code-aliased files (e.g. both hindi_train.csv and hi_train.csv)
    for seamless consumer compatibility.
    """
    PER_LANG_DIR.mkdir(parents=True, exist_ok=True)
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    created_files: List[Path] = []

    # Combined split collectors
    combined_splits: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    print("\n--- WRITING PROCESSED PER-LANGUAGE DATASETS ---")
    for lang_code, splits in splits_by_lang.items():
        lang_name = LANG_INFO[lang_code]["name"]

        for split_name in ["train", "val", "test"]:
            records = splits[split_name]
            # Accumulate into combined
            combined_splits[split_name].extend(records)

            df = pd.DataFrame(records)[CANONICAL_COLUMNS]

            # Primary naming: {language_name}_{split}.csv (e.g. hindi_train.csv)
            primary_file = PER_LANG_DIR / f"{lang_name}_{split_name}.csv"
            df.to_csv(primary_file, index=False, encoding="utf-8")
            created_files.append(primary_file)

            # Code alias naming: {language_code}_{split}.csv (e.g. hi_train.csv)
            code_file = PER_LANG_DIR / f"{lang_code}_{split_name}.csv"
            df.to_csv(code_file, index=False, encoding="utf-8")
            created_files.append(code_file)

            print(f"  Wrote: {primary_file.name} & {code_file.name} ({len(df):,} rows)")

    print("\n--- WRITING PROCESSED COMBINED DATASETS ---")
    for split_name in ["train", "val", "test"]:
        records = combined_splits[split_name]
        df = pd.DataFrame(records)[CANONICAL_COLUMNS]
        comb_file = COMBINED_DIR / f"combined_{split_name}.csv"
        df.to_csv(comb_file, index=False, encoding="utf-8")
        created_files.append(comb_file)
        print(f"  Wrote: {comb_file.name} ({len(df):,} rows)")

    return created_files


def run_comprehensive_qc(
    created_files: List[Path],
    raw_hashes_before: Dict[str, str],
) -> Dict[str, Any]:
    """
    Perform rigorous Quality Control audit on all written datasets.
    """
    print("\n" + "=" * 80)
    print("MANDATORY QUALITY CONTROL AUDIT ON WRITTEN PROCESSED DATASETS")
    print("=" * 80)

    qc_results: Dict[str, Any] = {
        "checks_passed": True,
        "row_counts": {},
        "class_distributions": {},
        "leakage_checks": {},
        "raw_integrity": True,
        "schema_verified": True,
    }

    # 1. Raw File Integrity Check
    print("\n[QC 1/6] Raw File Integrity (SHA-256 Verification)...")
    raw_hashes_after = get_raw_file_hashes()
    assert raw_hashes_before == raw_hashes_after, "CRITICAL ERROR: Raw files were modified during preprocessing!"
    print(f"  [PASS] All {len(raw_hashes_before)} raw files verified identical (0 bytes altered).")

    # Save raw file hash log
    hash_log_path = LOGS_DIR / "raw_file_hashes.json"
    with open(hash_log_path, "w", encoding="utf-8") as f:
        json.dump(raw_hashes_after, f, indent=2)

    # 2. Schema and Content Verification
    print("\n[QC 2/6] Canonical Schema and Value Range Verification...")
    for fpath in created_files:
        if not fpath.name.startswith("combined_") and len(fpath.name.split("_")[0]) <= 2:
            # Skip code alias duplicates in audit loop to avoid redundant check
            continue

        df = pd.read_csv(fpath, encoding="utf-8")
        assert list(df.columns) == CANONICAL_COLUMNS, f"Schema mismatch in {fpath.name}: {list(df.columns)}"

        # Check for empty / NaN texts
        empty_texts = df["text"].isna().sum() + (df["text"].astype(str).str.strip() == "").sum()
        assert empty_texts == 0, f"Found {empty_texts} empty texts in {fpath.name}!"

        # Check sentiment values in {0, 1, 2}
        invalid_sent = (~df["sentiment"].isin([0, 1, 2])).sum()
        assert invalid_sent == 0, f"Found {invalid_sent} invalid sentiment values in {fpath.name}!"

    print("  [PASS] All files adhere strictly to canonical schema. No empty text. Sentiment values in {0, 1, 2}.")

    # 3. Row Count Verification
    print("\n[QC 3/6] Row Count Verification vs. Expected Specifications...")
    row_count_records = []
    for lang_code, exp in EXPECTED_COUNTS.items():
        lang_name = LANG_INFO[lang_code]["name"]
        lang_totals = {"train": 0, "val": 0, "test": 0, "total": 0}

        for split_name in ["train", "val", "test"]:
            fpath = PER_LANG_DIR / f"{lang_name}_{split_name}.csv"
            df = pd.read_csv(fpath, encoding="utf-8")
            act_count = len(df)
            exp_count = exp[split_name]
            assert act_count == exp_count, f"Count mismatch in {fpath.name}: {act_count} != {exp_count}"
            lang_totals[split_name] = act_count

            # Record class counts
            cc = df["sentiment"].value_counts().to_dict()
            qc_results["class_distributions"][f"{lang_code}_{split_name}"] = {
                "neg_0": cc.get(0, 0),
                "neu_1": cc.get(1, 0),
                "pos_2": cc.get(2, 0),
                "total": act_count,
            }

        lang_totals["total"] = lang_totals["train"] + lang_totals["val"] + lang_totals["test"]
        assert lang_totals["total"] == exp["total"], f"Total mismatch for {lang_code}: {lang_totals['total']} != {exp['total']}"
        qc_results["row_counts"][lang_code] = lang_totals

        row_count_records.append({
            "language": lang_name,
            "code": lang_code,
            "train": lang_totals["train"],
            "val": lang_totals["val"],
            "test": lang_totals["test"],
            "total": lang_totals["total"],
        })
        print(f"  {LANG_INFO[lang_code]['label']:<10}: {lang_totals['train']:>7,d} train | {lang_totals['val']:>6,d} val | {lang_totals['test']:>6,d} test | {lang_totals['total']:>7,d} total [MATCH]")

    # Check Combined Counts
    comb_train_df = pd.read_csv(COMBINED_DIR / "combined_train.csv")
    comb_val_df = pd.read_csv(COMBINED_DIR / "combined_val.csv")
    comb_test_df = pd.read_csv(COMBINED_DIR / "combined_test.csv")

    assert len(comb_train_df) == 682_313, f"Combined train mismatch: {len(comb_train_df)}"
    assert len(comb_val_df) == 77_794, f"Combined val mismatch: {len(comb_val_df)}"
    assert len(comb_test_df) == 67_124, f"Combined test mismatch: {len(comb_test_df)}"
    grand_total = len(comb_train_df) + len(comb_val_df) + len(comb_test_df)
    assert grand_total == 827_231, f"Combined grand total mismatch: {grand_total}"

    row_count_records.append({
        "language": "COMBINED",
        "code": "all",
        "train": len(comb_train_df),
        "val": len(comb_val_df),
        "test": len(comb_test_df),
        "total": grand_total,
    })
    print(f"  {'COMBINED':<10}: {len(comb_train_df):>7,d} train | {len(comb_val_df):>6,d} val | {len(comb_test_df):>6,d} test | {grand_total:>7,d} total [MATCH]")
    print("  [PASS] 100% of row counts match verified specifications.")

    # Save row counts CSV
    pd.DataFrame(row_count_records).to_csv(LOGS_DIR / "row_counts.csv", index=False)

    # 4. Cross-Split Leakage Check (Intra-Language)
    print("\n[QC 4/6] Intra-Language Cross-Split Leakage Check...")
    for lang_code in LANG_INFO.keys():
        lang_name = LANG_INFO[lang_code]["name"]
        train_texts = set(pd.read_csv(PER_LANG_DIR / f"{lang_name}_train.csv")["text"])
        val_texts = set(pd.read_csv(PER_LANG_DIR / f"{lang_name}_val.csv")["text"])
        test_texts = set(pd.read_csv(PER_LANG_DIR / f"{lang_name}_test.csv")["text"])

        train_val_overlap = len(train_texts & val_texts)
        train_test_overlap = len(train_texts & test_texts)
        val_test_overlap = len(val_texts & test_texts)

        assert train_val_overlap == 0, f"Leakage: train-val overlap in {lang_name} ({train_val_overlap})"
        assert train_test_overlap == 0, f"Leakage: train-test overlap in {lang_name} ({train_test_overlap})"
        assert val_test_overlap == 0, f"Leakage: val-test overlap in {lang_name} ({val_test_overlap})"

    print("  [PASS] Zero intra-language cross-split leakage across all six languages.")

    # 5. Global Cross-Split Leakage Check (Combined)
    print("\n[QC 5/6] Global Cross-Split Leakage Check (Across All Languages)...")
    comb_train_texts = set(comb_train_df["text"])
    comb_val_texts = set(comb_val_df["text"])
    comb_test_texts = set(comb_test_df["text"])

    global_tv = len(comb_train_texts & comb_val_texts)
    global_tt = len(comb_train_texts & comb_test_texts)
    global_vt = len(comb_val_texts & comb_test_texts)

    assert global_tv == 0, f"Global train-val leakage: {global_tv}"
    assert global_tt == 0, f"Global train-test leakage: {global_tt}"
    assert global_vt == 0, f"Global val-test leakage: {global_vt}"
    print("  [PASS] Zero cross-split leakage globally across the combined dataset.")

    # 6. Class Distribution Logging
    print("\n[QC 6/6] Class Distribution Logging...")
    dist_rows = []
    for split_key, cd in qc_results["class_distributions"].items():
        lang_code, split_name = split_key.split("_")
        tot = cd["total"]
        dist_rows.append({
            "language": LANG_INFO[lang_code]["label"],
            "split": split_name,
            "negative_0": cd["neg_0"],
            "negative_pct": round(cd["neg_0"] / tot * 100, 2),
            "neutral_1": cd["neu_1"],
            "neutral_pct": round(cd["neu_1"] / tot * 100, 2),
            "positive_2": cd["pos_2"],
            "positive_pct": round(cd["pos_2"] / tot * 100, 2),
            "total": tot,
        })
    pd.DataFrame(dist_rows).to_csv(LOGS_DIR / "class_distributions.csv", index=False)
    print("  [PASS] Per-language class distributions logged to data/processed/logs/class_distributions.csv.")

    # Save complete QC summary
    with open(LOGS_DIR / "qc_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(qc_results, f, indent=2)

    return qc_results


def main():
    start_time = time.time()
    print("=" * 80)
    print("EXECUTING MULTILINGUAL PREPROCESSING AND PROCESSED DATASET GENERATION")
    print("=" * 80)

    # Step 1: Record SHA-256 before run
    print("\nRecording initial SHA-256 hashes of all raw dataset files...")
    raw_hashes_before = get_raw_file_hashes()
    print(f"Recorded SHA-256 hashes for {len(raw_hashes_before)} raw files.")

    # Step 2: Run all pipelines
    splits_by_lang = execute_pipeline_in_memory()

    # Step 3: Write datasets
    created_files = write_processed_datasets(splits_by_lang)

    # Step 4: Run mandatory QC
    qc_results = run_comprehensive_qc(created_files, raw_hashes_before)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"ALL PREPROCESSING AND QC CHECKS PASSED IN {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
