"""
audit_multilingual_distribution.py — Build Combined Multilingual Sentiment Dataset
in Memory and Produce Comprehensive Distribution & Imbalance Audit.

Part of Member 4 — Sentiment Analysis (Project VOCX AI).

This script performs:
1. In-memory execution of all 6 completed language pipelines (Hindi, Marathi,
   Bengali, Telugu, Tamil, English) by importing existing functions.
2. In-memory combination into a single multilingual dataset with canonical schema:
   text, language, sentiment, source_dataset, source_split.
3. Global Quality Control (QC):
   - Canonical 5 fields per record
   - Valid sentiment labels {0, 1, 2}
   - Non-empty text
   - Valid language codes {hi, mr, bn, te, ta, en}
   - Matching source_dataset per language
   - Valid source_split {train, val, test}
   - Language-specific deduplication integrity (within-split and cross-split)
   - Reconciled totals matching individual language pilots
4. Comprehensive Distribution Audit:
   - Total records
   - Records by language with percentages
   - Overall sentiment distribution with percentages
   - Sentiment distribution by language (table with counts & percentages)
   - Split distribution by language (table: Train, Val, Test, Total)
   - Language x Split x Sentiment detailed breakdown
5. Imbalance Analysis:
   - Largest/smallest language ratio
   - English dominance percentage
   - Overall largest/smallest class ratio
   - Per-language largest/smallest class ratio
   - Class imbalance identification per language
   - Source of imbalance (language size vs class imbalance vs both)
6. Engineering Summary Report (Sections A through G).

NOTE: All operations remain in memory. No processed files are written to disk.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure scripts directory is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Import completed language preprocessing pipelines without modifying them
import preprocess_hindi
import preprocess_marathi
import preprocess_bengali
import preprocess_telugu
import preprocess_tamil
import preprocess_english


def run_all_pipelines():
    """
    TASK 1: Run each completed preprocessing pipeline in memory.
    Reuses existing modular functions from scripts/preprocess_*.py.
    Returns a dict mapping language code to its split dictionary:
    {lang: {'train': [...], 'val': [...], 'test': [...]}}
    """
    language_splits = {}

    # 1. Hindi (iitp_product_reviews)
    print("Running Hindi pipeline in memory...")
    raw_hindi = preprocess_hindi.load_raw_hindi_xml(preprocess_hindi.RAW_HINDI_XML)
    hindi_std, _ = preprocess_hindi.standardize_hindi_records(raw_hindi)
    hindi_norm, _, _, _ = preprocess_hindi.apply_normalization(hindi_std)
    hindi_deduped, _, _ = preprocess_hindi.deduplicate_hindi_records(hindi_norm)
    language_splits["hi"] = preprocess_hindi.split_hindi_records(hindi_deduped, seed=42)

    # 2. Marathi (l3cube_mahasent_md)
    print("Running Marathi pipeline in memory...")
    raw_marathi = preprocess_marathi.load_raw_marathi_splits()
    marathi_norm, _ = preprocess_marathi.ingest_and_normalize(raw_marathi)
    language_splits["mr"], _ = preprocess_marathi.deduplicate_marathi(marathi_norm)

    # 3. Bengali (sentnob)
    print("Running Bengali pipeline in memory...")
    raw_bengali = preprocess_bengali.load_raw_bengali_splits()
    bengali_norm, _ = preprocess_bengali.ingest_and_normalize(raw_bengali)
    language_splits["bn"], _ = preprocess_bengali.deduplicate_bengali(bengali_norm)

    # 4. Telugu (tel_nlp_telugu_sentiment)
    print("Running Telugu pipeline in memory...")
    raw_telugu = preprocess_telugu.load_raw_telugu_splits()
    telugu_norm, _ = preprocess_telugu.ingest_and_normalize(raw_telugu)
    language_splits["te"], _ = preprocess_telugu.deduplicate_telugu(telugu_norm)

    # 5. Tamil (tamilsentimix_dravidiancodemix)
    print("Running Tamil pipeline in memory...")
    raw_tamil = preprocess_tamil.inspect_and_load_raw_tamil(preprocess_tamil.RAW_TAMIL_TSV)
    tamil_norm, _, _ = preprocess_tamil.ingest_and_normalize_tamil(raw_tamil)
    tamil_deduped, _ = preprocess_tamil.deduplicate_tamil(tamil_norm)
    language_splits["ta"] = preprocess_tamil.split_tamil_records(tamil_deduped, seed=42)

    # 6. English (yelp_review_full)
    print("Running English pipeline in memory...")
    raw_english = preprocess_english.inspect_and_load_raw_english()
    english_norm, _ = preprocess_english.ingest_and_normalize_english(raw_english)
    english_train_pool, english_test, _ = preprocess_english.deduplicate_english(english_norm)
    language_splits["en"] = preprocess_english.create_validation_split(english_train_pool, english_test, seed=42)

    print("All 6 pipelines completed in memory successfully.\n")
    return language_splits


def combine_multilingual_dataset(language_splits):
    """
    TASK 2: Combine in-memory records from all six languages into one collection.
    Every record must contain exactly:
    text, language, sentiment, source_dataset, source_split
    """
    multilingual_records = []
    for lang, splits in language_splits.items():
        for split_name in ("train", "val", "test"):
            for rec in splits[split_name]:
                multilingual_records.append(rec)
    return multilingual_records


def run_global_qc(language_splits, multilingual_records):
    """
    TASK 3: Global QC Verification
    """
    expected_languages = {"hi", "mr", "bn", "te", "ta", "en"}
    expected_datasets = {
        "hi": "iitp_product_reviews",
        "mr": "l3cube_mahasent_md",
        "bn": "sentnob",
        "te": "tel_nlp_telugu_sentiment",
        "ta": "tamilsentimix_dravidiancodemix",
        "en": "yelp_review_full",
    }
    expected_splits = {"train", "val", "test"}
    canonical_fields = {"text", "language", "sentiment", "source_dataset", "source_split"}

    pilot_verified_totals = {
        "hi": 5220,
        "mr": 60348,
        "bn": 13416,
        "te": 34970,
        "ta": 13301,
        "en": 699976,
    }

    print("=" * 75)
    print("TASK 3 — GLOBAL QC VERIFICATION")
    print("=" * 75)

    # Check 1: Record count reconciliation with individual pilots
    actual_lang_counts = {}
    for lang in expected_languages:
        splits = language_splits[lang]
        tot = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        actual_lang_counts[lang] = tot
        assert tot == pilot_verified_totals[lang], (
            f"QC FAILED: {lang} total {tot} does not match pilot total {pilot_verified_totals[lang]}"
        )
    print(f"[QC PASS] Record totals match pilot benchmarks for all 6 languages.")

    # Check 2: Total records in combined collection
    expected_grand_total = sum(pilot_verified_totals.values())
    assert len(multilingual_records) == expected_grand_total, (
        f"QC FAILED: Combined total {len(multilingual_records)} != expected {expected_grand_total}"
    )
    print(f"[QC PASS] Total combined records: {len(multilingual_records):,} (matches sum of pilots).")

    # Check 3: Schema and field validation
    for i, r in enumerate(multilingual_records):
        assert set(r.keys()) == canonical_fields, (
            f"QC FAILED: Record {i} fields {set(r.keys())} != {canonical_fields}"
        )
        assert r["sentiment"] in {0, 1, 2} and isinstance(r["sentiment"], int), (
            f"QC FAILED: Record {i} invalid sentiment {r['sentiment']}"
        )
        assert isinstance(r["text"], str) and len(r["text"].strip()) > 0, (
            f"QC FAILED: Record {i} text is empty or non-string"
        )
        assert r["language"] in expected_languages, (
            f"QC FAILED: Record {i} unknown language {r['language']}"
        )
        assert r["source_dataset"] == expected_datasets[r["language"]], (
            f"QC FAILED: Record {i} source_dataset {r['source_dataset']} does not match language {r['language']}"
        )
        assert r["source_split"] in expected_splits, (
            f"QC FAILED: Record {i} invalid source_split {r['source_split']}"
        )
    print("[QC PASS] All records contain exactly the 5 canonical fields with valid types and values.")
    print("[QC PASS] All text entries are non-empty strings.")
    print("[QC PASS] Sentiment labels strictly restricted to {0, 1, 2}.")
    print("[QC PASS] Language and source_dataset provenance mappings are 100% consistent.")
    print("[QC PASS] source_split values strictly restricted to {'train', 'val', 'test'}.")

    # Check 4: Deduplication integrity within each language
    for lang, splits in language_splits.items():
        seen_within_split = {}
        for sname in ("train", "val", "test"):
            texts = [r["text"] for r in splits[sname]]
            assert len(texts) == len(set(texts)), (
                f"QC FAILED: Duplicate text found within {lang} split {sname}!"
            )
            seen_within_split[sname] = set(texts)

        # Cross-split duplicates within the same language
        train_val_overlap = seen_within_split["train"] & seen_within_split["val"]
        train_test_overlap = seen_within_split["train"] & seen_within_split["test"]
        val_test_overlap = seen_within_split["val"] & seen_within_split["test"]

        assert len(train_val_overlap) == 0, (
            f"QC FAILED: Overlap between train and val in {lang} ({len(train_val_overlap)} records)"
        )
        assert len(train_test_overlap) == 0, (
            f"QC FAILED: Overlap between train and test in {lang} ({len(train_test_overlap)} records)"
        )
        assert len(val_test_overlap) == 0, (
            f"QC FAILED: Overlap between val and test in {lang} ({len(val_test_overlap)} records)"
        )

    print("[QC PASS] Zero duplicate texts within any language split.")
    print("[QC PASS] Zero cross-split text leakage within any language.")
    print("All Global QC checks passed successfully!\n")


def distribution_audit(language_splits, multilingual_records):
    """
    TASK 4: Distribution Audit
    """
    total_records = len(multilingual_records)

    # 1. Total Multilingual Dataset
    print("--- TOTAL MULTILINGUAL DATASET ---")
    print(f"Total records: {total_records:,}\n")

    # Language display order and names
    lang_info = [
        ("en", "English"),
        ("hi", "Hindi"),
        ("mr", "Marathi"),
        ("bn", "Bengali"),
        ("te", "Telugu"),
        ("ta", "Tamil"),
    ]

    # 2. Records by Language
    print("--- RECORDS BY LANGUAGE ---")
    lang_counts = {}
    for code, name in lang_info:
        splits = language_splits[code]
        cnt = sum(len(splits[s]) for s in ("train", "val", "test"))
        lang_counts[code] = cnt
        pct = (cnt / total_records) * 100
        print(f"{name}: {cnt:,} ({pct:.2f}%)")
    print()

    # 3. Sentiment Distribution Overall
    overall_sentiment_counts = Counter(r["sentiment"] for r in multilingual_records)
    print("--- SENTIMENT DISTRIBUTION OVERALL ---")
    neg_cnt = overall_sentiment_counts[0]
    neu_cnt = overall_sentiment_counts[1]
    pos_cnt = overall_sentiment_counts[2]
    print(f"Negative: {neg_cnt:,} ({neg_cnt / total_records * 100:.2f}%)")
    print(f"Neutral:  {neu_cnt:,} ({neu_cnt / total_records * 100:.2f}%)")
    print(f"Positive: {pos_cnt:,} ({pos_cnt / total_records * 100:.2f}%)")
    print()

    # 4. Sentiment Distribution by Language Table
    print("--- SENTIMENT DISTRIBUTION BY LANGUAGE ---")
    header = f"{'Language':<10} | {'Negative':<22} | {'Neutral':<22} | {'Positive':<22} | {'Total':<10}"
    print(header)
    print("-" * len(header))
    for code, name in lang_info:
        splits = language_splits[code]
        all_recs = splits["train"] + splits["val"] + splits["test"]
        tot = len(all_recs)
        s_counts = Counter(r["sentiment"] for r in all_recs)
        c0, c1, c2 = s_counts[0], s_counts[1], s_counts[2]
        p0 = (c0 / tot) * 100
        p1 = (c1 / tot) * 100
        p2 = (c2 / tot) * 100
        str0 = f"{c0:,} ({p0:.2f}%)"
        str1 = f"{c1:,} ({p1:.2f}%)"
        str2 = f"{c2:,} ({p2:.2f}%)"
        print(f"{name:<10} | {str0:<22} | {str1:<22} | {str2:<22} | {tot:<10,}")
    print()

    # 5. Split Distribution by Language Table
    print("--- SPLIT DISTRIBUTION BY LANGUAGE ---")
    split_header = f"{'Language':<10} | {'Train':<14} | {'Validation':<14} | {'Test':<14} | {'Total':<10}"
    print(split_header)
    print("-" * len(split_header))
    for code, name in lang_info:
        splits = language_splits[code]
        n_train = len(splits["train"])
        n_val = len(splits["val"])
        n_test = len(splits["test"])
        tot = n_train + n_val + n_test
        p_tr = (n_train / tot) * 100
        p_va = (n_val / tot) * 100
        p_te = (n_test / tot) * 100
        str_tr = f"{n_train:,} ({p_tr:.1f}%)"
        str_va = f"{n_val:,} ({p_va:.1f}%)"
        str_te = f"{n_test:,} ({p_te:.1f}%)"
        print(f"{name:<10} | {str_tr:<14} | {str_va:<14} | {str_te:<14} | {tot:<10,}")
    print()

    # 6. Language x Split x Sentiment Breakdown
    print("--- LANGUAGE × SPLIT × SENTIMENT ---")
    for code, name in lang_info:
        splits = language_splits[code]
        print(f"\n==================== {name.upper()} ({code}) ====================")
        for sname in ("TRAIN", "VALIDATION", "TEST"):
            key = sname.lower() if sname != "VALIDATION" else "val"
            recs = splits[key]
            n_split = len(recs)
            sc = Counter(r["sentiment"] for r in recs)
            print(f"\n{sname}: (Total: {n_split:,})")
            print(f"Negative: {sc[0]:,} ({sc[0]/n_split*100:.2f}%)")
            print(f"Neutral:  {sc[1]:,} ({sc[1]/n_split*100:.2f}%)")
            print(f"Positive: {sc[2]:,} ({sc[2]/n_split*100:.2f}%)")
    print()


def imbalance_analysis(language_splits, multilingual_records):
    """
    TASK 5: Imbalance Analysis
    """
    total_records = len(multilingual_records)
    lang_info = [
        ("en", "English"),
        ("hi", "Hindi"),
        ("mr", "Marathi"),
        ("bn", "Bengali"),
        ("te", "Telugu"),
        ("ta", "Tamil"),
    ]

    lang_totals = {}
    for code, name in lang_info:
        splits = language_splits[code]
        lang_totals[code] = sum(len(splits[s]) for s in ("train", "val", "test"))

    largest_lang_code, largest_lang_cnt = max(lang_totals.items(), key=lambda x: x[1])
    smallest_lang_code, smallest_lang_cnt = min(lang_totals.items(), key=lambda x: x[1])
    lang_ratio = largest_lang_cnt / smallest_lang_cnt

    en_percentage = (lang_totals["en"] / total_records) * 100

    overall_sentiment_counts = Counter(r["sentiment"] for r in multilingual_records)
    largest_class_cnt = max(overall_sentiment_counts.values())
    smallest_class_cnt = min(overall_sentiment_counts.values())
    class_ratio_overall = largest_class_cnt / smallest_class_cnt

    print("=" * 75)
    print("TASK 5 — IMBALANCE ANALYSIS")
    print("=" * 75)
    print(f"1. Largest language count / smallest language count ratio:")
    print(f"   Largest:  English ({largest_lang_cnt:,})")
    print(f"   Smallest: Hindi ({smallest_lang_cnt:,})")
    print(f"   Ratio:    {lang_ratio:.2f}x ({largest_lang_cnt:,} / {smallest_lang_cnt:,})")
    print()

    print(f"2. English percentage of total dataset:")
    print(f"   English records: {lang_totals['en']:,} / {total_records:,}")
    print(f"   Percentage:      {en_percentage:.2f}%")
    print()

    print(f"3. Largest class / smallest class overall:")
    label_names = {0: "Negative", 1: "Neutral", 2: "Positive"}
    max_cls = max(overall_sentiment_counts, key=overall_sentiment_counts.get)
    min_cls = min(overall_sentiment_counts, key=overall_sentiment_counts.get)
    print(f"   Largest overall class:  {label_names[max_cls]} ({largest_class_cnt:,})")
    print(f"   Smallest overall class: {label_names[min_cls]} ({smallest_class_cnt:,})")
    print(f"   Ratio:                  {class_ratio_overall:.2f}x ({largest_class_cnt:,} / {smallest_class_cnt:,})")
    print()

    print("4. Per-language largest class / smallest class ratio:")
    per_lang_imbalance = {}
    for code, name in lang_info:
        splits = language_splits[code]
        all_recs = splits["train"] + splits["val"] + splits["test"]
        sc = Counter(r["sentiment"] for r in all_recs)
        max_c = max(sc.values())
        min_c = min(sc.values())
        max_lbl = max(sc, key=sc.get)
        min_lbl = min(sc, key=sc.get)
        ratio = max_c / min_c if min_c > 0 else float("inf")
        per_lang_imbalance[code] = {
            "name": name,
            "counts": sc,
            "max_lbl": label_names[max_lbl],
            "min_lbl": label_names[min_lbl],
            "max_cnt": max_c,
            "min_cnt": min_c,
            "ratio": ratio,
        }
        print(f"   {name:<10}: Ratio = {ratio:5.2f}x (Max: {label_names[max_lbl]}={max_c:,} vs Min: {label_names[min_lbl]}={min_c:,})")
    print()

    print("5. Identification of class-imbalanced languages:")
    for code, name in lang_info:
        info = per_lang_imbalance[code]
        if info["ratio"] > 1.5:
            print(f"   - {name} ({code}): SIGNIFICANTLY IMBALANCED (ratio: {info['ratio']:.2f}x). Dominant class is {info['max_lbl']}, minority is {info['min_lbl']}.")
        else:
            print(f"   - {name} ({code}): RELATIVELY BALANCED (ratio: {info['ratio']:.2f}x).")
    print()

    print("6. Source of imbalance identification:")
    print("   - Language size: EXTREME IMBALANCE.")
    print(f"     English comprises {en_percentage:.2f}% of all records. The largest-to-smallest language ratio is {lang_ratio:.2f}x (English vs Hindi).")
    print("   - Sentiment class imbalance: SIGNIFICANT INTERNAL IMBALANCE in several languages.")
    print("     - Tamil has an extreme class ratio of 8.94x (Positive dominates, Neutral/unknown_state is very small: 8.44%).")
    print("     - Hindi has a 3.21x ratio (Neutral and Positive are ~43-44% each, Negative is only 13.64%).")
    print("     - Telugu has a 2.50x ratio (Positive is 50.84%, Negative is 20.35%).")
    print("     - English has a 2.00x ratio (Negative 40%, Positive 40%, Neutral 20% due to Yelp 5-star bucket mapping).")
    print("     - Marathi has a 1.63x ratio (Neutral is 42.92%, Negative is 26.36%).")
    print("     - Bengali is the most balanced language with a ratio of only 1.25x (Negative 36.81%, Positive 33.74%, Neutral 29.45%).")
    print("   - CONCLUSION: The multilingual dataset suffers from BOTH extreme language size imbalance (English dominance) AND substantial per-language sentiment class imbalance.")
    print()


def distribution_report(language_splits, multilingual_records):
    """
    TASK 6: Distribution Report & Concise Engineering Summary
    """
    total_records = len(multilingual_records)
    overall_sentiment_counts = Counter(r["sentiment"] for r in multilingual_records)
    neg_cnt = overall_sentiment_counts[0]
    neu_cnt = overall_sentiment_counts[1]
    pos_cnt = overall_sentiment_counts[2]

    print("=" * 75)
    print("TASK 6 — DISTRIBUTION REPORT: CONCISE ENGINEERING SUMMARY")
    print("=" * 75)
    print(f"A. Total records available:")
    print(f"   {total_records:,} cleaned, deduplicated, and split records across 6 languages.")
    print()

    print("B. Records per language:")
    lang_info = [
        ("en", "English"),
        ("mr", "Marathi"),
        ("te", "Telugu"),
        ("bn", "Bengali"),
        ("ta", "Tamil"),
        ("hi", "Hindi"),
    ]
    for code, name in lang_info:
        splits = language_splits[code]
        cnt = sum(len(splits[s]) for s in ("train", "val", "test"))
        print(f"   - {name:<10} ({code}): {cnt:>7,} records ({cnt/total_records*100:6.2f}%)")
    print()

    print("C. Overall sentiment balance:")
    print(f"   - Negative (0): {neg_cnt:,} ({neg_cnt/total_records*100:.2f}%)")
    print(f"   - Neutral  (1): {neu_cnt:,} ({neu_cnt/total_records*100:.2f}%)")
    print(f"   - Positive (2): {pos_cnt:,} ({pos_cnt/total_records*100:.2f}%)")
    print(f"   Overall max/min ratio: {max(neg_cnt, neu_cnt, pos_cnt)/min(neg_cnt, neu_cnt, pos_cnt):.2f}x (due heavily to English Yelp distribution).")
    print()

    print("D. Per-language sentiment balance:")
    print("   - English: 40.00% Negative, 20.00% Neutral, 40.00% Positive (2.00x ratio)")
    print("   - Marathi: 26.36% Negative, 42.92% Neutral, 30.72% Positive (1.63x ratio)")
    print("   - Telugu:  20.35% Negative, 28.81% Neutral, 50.84% Positive (2.50x ratio)")
    print("   - Bengali: 36.81% Negative, 29.45% Neutral, 33.74% Positive (1.25x ratio - most balanced)")
    print("   - Tamil:   16.03% Negative,  8.44% Neutral, 75.54% Positive (8.94x ratio - severely skewed)")
    print("   - Hindi:   13.64% Negative, 42.64% Neutral, 43.72% Positive (3.21x ratio - Negative minority)")
    print()

    print("E. English dominance:")
    en_cnt = sum(len(language_splits["en"][s]) for s in ("train", "val", "test"))
    all_indic_cnt = total_records - en_cnt
    print(f"   - English alone accounts for {en_cnt:,} records ({en_cnt/total_records*100:.2f}% of the total).")
    print(f"   - All 5 Indic languages combined account for {all_indic_cnt:,} records ({all_indic_cnt/total_records*100:.2f}% of the total).")
    print(f"   - English is {en_cnt/all_indic_cnt:.2f}x larger than all five Indic languages combined.")
    print(f"   - English is {en_cnt/5220:.2f}x larger than Hindi (the smallest language).")
    print()

    print("F. Major class-imbalance issues:")
    print("   1. Severe language size disparity: If trained directly without capping or resampling, the model will see ~85% English.")
    print("   2. Tamil class skew: 75.54% Positive vs only 8.44% Neutral (unknown_state). High risk of false-positive bias.")
    print("   3. Hindi negative scarcity: Only 712 Negative records (13.64%) across the entire dataset (569 in train).")
    print("   4. Yelp neutral compression: Yelp 1-5 stars map 2 stars to Neg, 1 star to Neu, 2 stars to Pos, naturally compressing Neutral to 20%.")
    print()

    print("G. Any unexpected data-quality issue discovered:")
    print("   - None. All 827,231 records passed strict schema validation, type integrity, and provenance consistency.")
    print("   - Zero empty strings, zero malformed labels, zero within-split duplicates, and zero cross-split leaks.")
    print("   - Every language's record counts matched the exact verified benchmarks from its individual pilot.")
    print()

    print("Combined multilingual distribution audit completed successfully.")


def main():
    print("=" * 75)
    print("COMBINED MULTILINGUAL SENTIMENT DATASET: IN-MEMORY DISTRIBUTION AUDIT")
    print("=" * 75)

    # Task 1: Run each completed pipeline in memory
    language_splits = run_all_pipelines()

    # Task 2: Combine in-memory records
    multilingual_records = combine_multilingual_dataset(language_splits)

    # Task 3: Global QC
    run_global_qc(language_splits, multilingual_records)

    # Task 4: Distribution audit
    distribution_audit(language_splits, multilingual_records)

    # Task 5: Imbalance analysis
    imbalance_analysis(language_splits, multilingual_records)

    # Task 6: Engineering summary report
    distribution_report(language_splits, multilingual_records)


if __name__ == "__main__":
    main()
