"""
audit_global_text_leakage.py — Global Exact-Text Cross-Language Leakage Audit

Part of Member 4 — Sentiment Analysis (Project VOCX AI).

PURPOSE:
    The previous multilingual distribution audit verified that within each language
    there are zero within-split duplicates and zero cross-split text leaks.
    This script extends that audit GLOBALLY: it checks whether identical normalized
    text appears across DIFFERENT languages or across their train/val/test splits
    when all six language datasets are considered together.

This is an AUDIT ONLY.
    - No records are removed or modified.
    - No preprocessing rules are changed.
    - No processed files are written.
    - No balancing, capping, or model training.

Languages audited:  hi, mr, bn, te, ta, en
"""

import sys
from collections import defaultdict
from pathlib import Path

# Safe UTF-8 console output for Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import preprocess_hindi
import preprocess_marathi
import preprocess_bengali
import preprocess_telugu
import preprocess_tamil
import preprocess_english


# ---------------------------------------------------------------------------
# Step 0 — Run all six pipelines in memory (exact same logic as audit_multilingual_distribution.py)
# ---------------------------------------------------------------------------

def run_all_pipelines():
    """Executes all six completed language pipelines in memory."""
    language_splits = {}

    print("Running Hindi pipeline...")
    raw = preprocess_hindi.load_raw_hindi_xml(preprocess_hindi.RAW_HINDI_XML)
    std, _ = preprocess_hindi.standardize_hindi_records(raw)
    norm, _, _, _ = preprocess_hindi.apply_normalization(std)
    deduped, _, _ = preprocess_hindi.deduplicate_hindi_records(norm)
    language_splits["hi"] = preprocess_hindi.split_hindi_records(deduped, seed=42)

    print("Running Marathi pipeline...")
    raw = preprocess_marathi.load_raw_marathi_splits()
    norm, _ = preprocess_marathi.ingest_and_normalize(raw)
    language_splits["mr"], _ = preprocess_marathi.deduplicate_marathi(norm)

    print("Running Bengali pipeline...")
    raw = preprocess_bengali.load_raw_bengali_splits()
    norm, _ = preprocess_bengali.ingest_and_normalize(raw)
    language_splits["bn"], _ = preprocess_bengali.deduplicate_bengali(norm)

    print("Running Telugu pipeline...")
    raw = preprocess_telugu.load_raw_telugu_splits()
    norm, _ = preprocess_telugu.ingest_and_normalize(raw)
    language_splits["te"], _ = preprocess_telugu.deduplicate_telugu(norm)

    print("Running Tamil pipeline...")
    raw = preprocess_tamil.inspect_and_load_raw_tamil(preprocess_tamil.RAW_TAMIL_TSV)
    norm, _, _ = preprocess_tamil.ingest_and_normalize_tamil(raw)
    deduped, _ = preprocess_tamil.deduplicate_tamil(norm)
    language_splits["ta"] = preprocess_tamil.split_tamil_records(deduped, seed=42)

    print("Running English pipeline...")
    raw = preprocess_english.inspect_and_load_raw_english()
    norm, _ = preprocess_english.ingest_and_normalize_english(raw)
    train_pool, test_recs, _ = preprocess_english.deduplicate_english(norm)
    language_splits["en"] = preprocess_english.create_validation_split(train_pool, test_recs, seed=42)

    print("All 6 pipelines completed.\n")
    return language_splits


def flatten_records(language_splits):
    """Flatten all language/split records into one list."""
    records = []
    for lang, splits in language_splits.items():
        for split_name in ("train", "val", "test"):
            for rec in splits[split_name]:
                records.append(rec)
    return records


# ---------------------------------------------------------------------------
# TASK 1 — Global exact-text grouping
# ---------------------------------------------------------------------------

def build_global_text_groups(records):
    """
    Group every record by its normalized text (regardless of language).
    Returns a dict: {normalized_text: [list of record dicts]}
    """
    groups = defaultdict(list)
    for rec in records:
        groups[rec["text"]].append(rec)
    return groups


# ---------------------------------------------------------------------------
# TASK 2 — Categorize duplicate groups
# ---------------------------------------------------------------------------

def categorize_groups(groups):
    """
    For every normalized text that appears more than once, classify the group.

    Categories:
      A. same_lang_same_label    — same language, same sentiment (any split)
      B. cross_lang_same_label   — different languages, same sentiment
      C. cross_lang_conflict     — different languages, conflicting sentiment
      D. same_lang_conflict      — same language, conflicting sentiment (already caught by language-level dedup)

    A single group can belong to multiple categories (e.g., cross-language AND conflicting).
    We use mutually exclusive primary classification:
      Priority: D > C > A/B split by cross-lang flag
    """
    duplicate_groups = {k: v for k, v in groups.items() if len(v) > 1}

    cat_a = []  # same-language same-label
    cat_b = []  # cross-language same-label
    cat_c = []  # cross-language conflicting-label
    cat_d = []  # same-language conflicting-label

    for text, recs in duplicate_groups.items():
        langs = set(r["language"] for r in recs)
        sentiments = set(r["sentiment"] for r in recs)
        is_cross_lang = len(langs) > 1
        has_conflict = len(sentiments) > 1

        if not is_cross_lang and has_conflict:
            cat_d.append((text, recs))
        elif is_cross_lang and has_conflict:
            cat_c.append((text, recs))
        elif is_cross_lang and not has_conflict:
            cat_b.append((text, recs))
        else:
            # same language, same label (same-label intra-language residuals — unexpected)
            cat_a.append((text, recs))

    return duplicate_groups, cat_a, cat_b, cat_c, cat_d


# ---------------------------------------------------------------------------
# TASK 3 — Cross-split risk
# ---------------------------------------------------------------------------

def cross_split_risk(duplicate_groups):
    """
    For every group where the same normalized text appears across:
      - train & val (any language combo)
      - train & test
      - val & test
    Report:
      - within same language
      - across different languages
    """
    tv_groups = []   # train & val overlap
    tt_groups = []   # train & test overlap
    vt_groups = []   # val & test overlap

    for text, recs in duplicate_groups.items():
        splits_present = set(r["source_split"] for r in recs)
        langs = set(r["language"] for r in recs)
        is_cross_lang = len(langs) > 1

        if "train" in splits_present and "val" in splits_present:
            tv_groups.append((text, recs, is_cross_lang))
        if "train" in splits_present and "test" in splits_present:
            tt_groups.append((text, recs, is_cross_lang))
        if "val" in splits_present and "test" in splits_present:
            vt_groups.append((text, recs, is_cross_lang))

    def count_records(group_list):
        """Count total records involved (all recs in each group)."""
        return sum(len(recs) for _, recs, _ in group_list)

    def split_by_lang(group_list):
        same = [(t, r) for t, r, cl in group_list if not cl]
        cross = [(t, r) for t, r, cl in group_list if cl]
        return same, cross

    return {
        "tv": tv_groups,
        "tt": tt_groups,
        "vt": vt_groups,
        "tv_records": count_records(tv_groups),
        "tt_records": count_records(tt_groups),
        "vt_records": count_records(vt_groups),
        "tv_same_lang": split_by_lang(tv_groups)[0],
        "tv_cross_lang": split_by_lang(tv_groups)[1],
        "tt_same_lang": split_by_lang(tt_groups)[0],
        "tt_cross_lang": split_by_lang(tt_groups)[1],
        "vt_same_lang": split_by_lang(vt_groups)[0],
        "vt_cross_lang": split_by_lang(vt_groups)[1],
    }


# ---------------------------------------------------------------------------
# TASK 4 — Report
# ---------------------------------------------------------------------------

def print_report(records, groups, duplicate_groups, cat_a, cat_b, cat_c, cat_d, cross_split):
    total_records = len(records)
    unique_texts = len(groups)
    multi_texts = len(duplicate_groups)
    total_dup_occurrences = sum(len(v) - 1 for v in duplicate_groups.values())

    print("=" * 75)
    print("--- GLOBAL EXACT-TEXT AUDIT ---")
    print("=" * 75)
    print(f"Total combined records:                {total_records:,}")
    print(f"Unique normalized texts:               {unique_texts:,}")
    print(f"Normalized texts occurring > once:     {multi_texts:,}")
    print(f"Total duplicate occurrences beyond 1st:{total_dup_occurrences:,}")
    print()

    # --- Category counts ---
    print("--- DUPLICATE GROUP CATEGORIES ---")

    def affected_records(cat):
        return sum(len(recs) for _, recs in cat)

    print(f"Same-language same-label:              {len(cat_a):,} groups  ({affected_records(cat_a):,} records)")
    print(f"Same-language conflicting-label:       {len(cat_d):,} groups  ({affected_records(cat_d):,} records)")
    print(f"Cross-language same-label:             {len(cat_b):,} groups  ({affected_records(cat_b):,} records)")
    print(f"Cross-language conflicting-label:      {len(cat_c):,} groups  ({affected_records(cat_c):,} records)")
    print()

    # --- Cross-split groups ---
    print("--- CROSS-SPLIT GROUPS ---")
    print(f"Train ↔ Validation:")
    print(f"  Total groups:         {len(cross_split['tv']):,}")
    print(f"  Affected records:     {cross_split['tv_records']:,}")
    print(f"  Within same language: {len(cross_split['tv_same_lang']):,} groups")
    print(f"  Across languages:     {len(cross_split['tv_cross_lang']):,} groups")
    print()
    print(f"Train ↔ Test:")
    print(f"  Total groups:         {len(cross_split['tt']):,}")
    print(f"  Affected records:     {cross_split['tt_records']:,}")
    print(f"  Within same language: {len(cross_split['tt_same_lang']):,} groups")
    print(f"  Across languages:     {len(cross_split['tt_cross_lang']):,} groups")
    print()
    print(f"Validation ↔ Test:")
    print(f"  Total groups:         {len(cross_split['vt']):,}")
    print(f"  Affected records:     {cross_split['vt_records']:,}")
    print(f"  Within same language: {len(cross_split['vt_same_lang']):,} groups")
    print(f"  Across languages:     {len(cross_split['vt_cross_lang']):,} groups")
    print()

    # --- Cross-language pair details ---
    print("--- CROSS-LANGUAGE DETAILS ---")
    lang_names = {"hi": "Hindi", "mr": "Marathi", "bn": "Bengali", "te": "Telugu", "ta": "Tamil", "en": "English"}
    lang_order = ["en", "hi", "mr", "bn", "te", "ta"]

    # Build language-pair -> groups mapping
    pair_groups = defaultdict(list)  # (langA, langB): [(text, recs)]
    for text, recs in duplicate_groups.items():
        langs_present = set(r["language"] for r in recs)
        if len(langs_present) < 2:
            continue
        langs_sorted = sorted(langs_present, key=lambda l: lang_order.index(l))
        for i in range(len(langs_sorted)):
            for j in range(i + 1, len(langs_sorted)):
                pair_key = (langs_sorted[i], langs_sorted[j])
                pair_groups[pair_key].append((text, recs))

    # Full cross-language table
    print(f"\n{'Language A':<12} | {'Language B':<12} | {'Duplicate groups':>16} | {'Affected records':>16}")
    print("-" * 66)
    has_any_pair = False
    for la in lang_order:
        for lb in lang_order:
            if la >= lb:
                continue
            key = (la, lb)
            if key in pair_groups:
                grp_list = pair_groups[key]
                n_groups = len(grp_list)
                n_recs = sum(len(recs) for _, recs in grp_list)
                print(f"{lang_names[la]:<12} | {lang_names[lb]:<12} | {n_groups:>16,} | {n_recs:>16,}")
                has_any_pair = True
    if not has_any_pair:
        print("  (No cross-language exact-text matches found)")
    print()

    # Cross-language + cross-split subset
    print("Cross-language AND cross-split matches:")
    print(f"{'Language A':<12} | {'Language B':<12} | {'Duplicate groups':>16} | {'Affected records':>16}")
    print("-" * 66)
    has_cross_split_cross_lang = False
    for la in lang_order:
        for lb in lang_order:
            if la >= lb:
                continue
            key = (la, lb)
            if key not in pair_groups:
                continue
            filtered = []
            for text, recs in pair_groups[key]:
                splits_in_group = set(r["source_split"] for r in recs)
                if len(splits_in_group) > 1:
                    filtered.append((text, recs))
            if filtered:
                n_recs = sum(len(recs) for _, recs in filtered)
                print(f"{lang_names[la]:<12} | {lang_names[lb]:<12} | {len(filtered):>16,} | {n_recs:>16,}")
                has_cross_split_cross_lang = True
    if not has_cross_split_cross_lang:
        print("  (No cross-language + cross-split matches found)")
    print()

    # Cross-language + conflicting sentiment subset
    print("Cross-language AND conflicting-sentiment matches:")
    print(f"{'Language A':<12} | {'Language B':<12} | {'Duplicate groups':>16} | {'Affected records':>16}")
    print("-" * 66)
    has_conflict_cross_lang = False
    for la in lang_order:
        for lb in lang_order:
            if la >= lb:
                continue
            key = (la, lb)
            if key not in pair_groups:
                continue
            filtered = []
            for text, recs in pair_groups[key]:
                sentiments_in_group = set(r["sentiment"] for r in recs)
                if len(sentiments_in_group) > 1:
                    filtered.append((text, recs))
            if filtered:
                n_recs = sum(len(recs) for _, recs in filtered)
                print(f"{lang_names[la]:<12} | {lang_names[lb]:<12} | {len(filtered):>16,} | {n_recs:>16,}")
                has_conflict_cross_lang = True
    if not has_conflict_cross_lang:
        print("  (No cross-language conflicting-sentiment matches found)")
    print()


# ---------------------------------------------------------------------------
# TASK 5 — Examples (up to 10 cross-language matches)
# ---------------------------------------------------------------------------

def print_examples(cat_b, cat_c):
    """Print up to 10 examples of cross-language exact-text matches."""
    all_cross = cat_b + cat_c
    label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

    print("--- CROSS-LANGUAGE EXACT-TEXT MATCH EXAMPLES (up to 10) ---")
    if not all_cross:
        print("  (No cross-language exact-text matches found)")
        print()
        return

    shown = 0
    for text, recs in all_cross:
        if shown >= 10:
            break
        preview = text[:120].replace("\n", " ")
        print(f"\nText ({len(text)} chars): {repr(preview)}{'...' if len(text) > 120 else ''}")
        for r in recs:
            print(f"  Language: {r['language']:<4}  Split: {r['source_split']:<6}  Sentiment: {label_map[r['sentiment']]}")
        shown += 1

    print()


# ---------------------------------------------------------------------------
# TASK 6 — Interpretation summary
# ---------------------------------------------------------------------------

def print_interpretation(records, duplicate_groups, cat_b, cat_c, cross_split):
    total_records = len(records)
    multi_texts = len(duplicate_groups)
    total_cross_lang = len(cat_b) + len(cat_c)
    total_cross_lang_recs = sum(len(r) for _, r in cat_b) + sum(len(r) for _, r in cat_c)
    same_label_cross = len(cat_b)
    conflict_cross = len(cat_c)

    all_cross_split_groups = len(cross_split["tv"]) + len(cross_split["tt"]) + len(cross_split["vt"])
    all_cross_split_recs = cross_split["tv_records"] + cross_split["tt_records"] + cross_split["vt_records"]

    cross_split_cross_lang_count = (
        len(cross_split["tv_cross_lang"])
        + len(cross_split["tt_cross_lang"])
        + len(cross_split["vt_cross_lang"])
    )

    print("=" * 75)
    print("TASK 6 — INTERPRETATION SUMMARY")
    print("=" * 75)

    print("1. Is there any exact normalized-text leakage across train/val/test when ALL languages are considered together?")
    if all_cross_split_groups > 0:
        print(f"   YES. Across all 6 languages combined, there are {all_cross_split_groups:,} text groups that appear")
        print(f"   in more than one split, affecting {all_cross_split_recs:,} records.")
        print(f"   Of these, {cross_split_cross_lang_count:,} groups involve text appearing in DIFFERENT languages across splits.")
        same_lang_cs = all_cross_split_groups - cross_split_cross_lang_count
        print(f"   The remaining {same_lang_cs:,} groups involve the same language (unexpected — check language dedup).")
    else:
        print("   NO. Zero text groups appear across train/val/test splits in any cross-language combination.")
    print()

    print("2. How many affected records are there?")
    print(f"   Cross-split groups (any language):       {all_cross_split_groups:,} groups / {all_cross_split_recs:,} records")
    print(f"   Cross-language matches (all splits):     {total_cross_lang:,} groups / {total_cross_lang_recs:,} records")
    print(f"   Cross-language + cross-split:            {cross_split_cross_lang_count:,} groups")
    print()

    print("3. Is the overlap mostly same-label or conflicting-label?")
    if total_cross_lang == 0:
        print("   No cross-language matches — not applicable.")
    else:
        same_pct = (same_label_cross / total_cross_lang) * 100
        conf_pct = (conflict_cross / total_cross_lang) * 100
        print(f"   Same-label (cat B):        {same_label_cross:,} groups ({same_pct:.1f}%)")
        print(f"   Conflicting-label (cat C): {conflict_cross:,} groups ({conf_pct:.1f}%)")
        if conf_pct < 10:
            print("   Predominantly SAME-LABEL. Conflicting-label matches are a minority.")
        elif conf_pct > 50:
            print("   Predominantly CONFLICTING-LABEL. High risk of label noise across languages.")
        else:
            print("   Mixed: both same-label and conflicting-label cross-language matches present.")
    print()

    print("4. Is the overlap small enough to inspect manually, or large enough to materially affect evaluation?")
    total_dup_cross = total_cross_lang_recs
    cross_pct = (total_dup_cross / total_records * 100) if total_records > 0 else 0
    cross_split_pct = (all_cross_split_recs / total_records * 100) if total_records > 0 else 0
    print(f"   Total records in cross-language groups:    {total_dup_cross:,}  ({cross_pct:.4f}% of 827,231)")
    print(f"   Total records in any cross-split groups:   {all_cross_split_recs:,}  ({cross_split_pct:.4f}% of 827,231)")
    if total_dup_cross == 0:
        print("   Zero cross-language matches — no manual investigation needed.")
    elif total_dup_cross <= 1000:
        print("   The count is small enough to investigate manually if desired.")
    else:
        print("   The count is large enough that it could materially affect evaluation if not addressed.")

    if cross_split_cross_lang_count == 0:
        print()
        print("   KEY FINDING: There are ZERO cases where the same text appears in both a")
        print("   training split AND an evaluation split (val/test) across different languages.")
        print("   This means evaluation integrity is preserved even globally across all six languages.")
    else:
        print()
        print(f"   KEY FINDING: {cross_split_cross_lang_count:,} text groups span BOTH a training split AND")
        print(f"   an evaluation split across different languages. This is a potential")
        print(f"   cross-lingual train→eval leakage risk that should be reviewed.")
    print()

    print("Global multilingual exact-text audit completed successfully.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 75)
    print("GLOBAL MULTILINGUAL EXACT-TEXT LEAKAGE AUDIT")
    print("Audit-only: no records removed, no files written")
    print("=" * 75)
    print()

    # Build all in-memory records
    language_splits = run_all_pipelines()
    records = flatten_records(language_splits)
    print(f"Total records loaded: {len(records):,}\n")

    # Task 1: Global text grouping
    print("Building global text groups...")
    groups = build_global_text_groups(records)
    print(f"Global text groups built. {len(groups):,} unique texts.\n")

    # Task 2: Categorize
    print("Categorizing duplicate groups...")
    duplicate_groups, cat_a, cat_b, cat_c, cat_d = categorize_groups(groups)
    print(f"Categorization done. {len(duplicate_groups):,} texts appear more than once.\n")

    # Task 3: Cross-split risk
    print("Computing cross-split risk...\n")
    cross_split = cross_split_risk(duplicate_groups)

    # Task 4: Report
    print_report(records, groups, duplicate_groups, cat_a, cat_b, cat_c, cat_d, cross_split)

    # Task 5: Examples
    print_examples(cat_b, cat_c)

    # Task 6: Interpretation
    print_interpretation(records, duplicate_groups, cat_b, cat_c, cross_split)


if __name__ == "__main__":
    main()
