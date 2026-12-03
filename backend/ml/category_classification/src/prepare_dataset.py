"""
Reproducible Dataset Preparation Pipeline for VOCX AI Category Classification.

Loads the primary Bitext Retail/E-commerce dataset and explicitly justified
supplementary real-world customer query datasets (mteb/banking77 and filtered
English tickets from Tobi-Bueck/customer-support-tickets), maps labels to the
five required categories (Payment, Delivery, Refund, Technical, Login), cleans
mislabelled/duplicate rows, verifies zero train/val/test data leakage, and saves
stratified 80/10/10 splits plus full audit statistics.
"""

import json
import re
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BANKING77_INTENT_MAP,
    BANKING77_RAW_FILE,
    BITEXT_INTENT_MAP,
    BITEXT_RAW_FILE,
    CATEGORIES,
    LABEL_TO_ID,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TOBI_TICKETS_RAW_FILE,
)
from .preprocessing import preprocess_text


_RETURN_STEM_RE = re.compile(r"(?:return|retun|returm|refund|reimburs|send\s+back)", re.IGNORECASE)
_TECH_BUG_RE = re.compile(r"(?:crash|freeze|frozen|unresponsive|bug|error|glitch|update|app|website|software)", re.IGNORECASE)


def load_and_map_bitext(raw_path: Path = BITEXT_RAW_FILE) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Bitext Retail/E-commerce dataset, map intents, and remove mislabelled rows."""
    df_raw = pd.read_csv(raw_path)
    original_rows = len(df_raw)
    missing_values = int(df_raw[["instruction", "intent", "category"]].isnull().sum().sum())

    # Drop missing text/intent rows
    df = df_raw.dropna(subset=["instruction", "intent"]).copy()

    # Keep only intents mapped to the 5 target categories
    df_mapped = df[df["intent"].isin(BITEXT_INTENT_MAP)].copy()
    mapped_before_mislabel = len(df_mapped)
    irrelevant_removed = len(df) - mapped_before_mislabel

    # Identify and remove mislabelled 'return_product_in_store' rows that are actually
    # general store-availability/product-info inquiries with no return/refund mention
    is_in_store_return = df_mapped["intent"] == "return_product_in_store"
    has_return_signal = df_mapped["instruction"].astype(str).str.contains(_RETURN_STEM_RE, regex=True)
    mislabelled_mask = is_in_store_return & (~has_return_signal)
    mislabelled_removed = int(mislabelled_mask.sum())
    df_mapped = df_mapped[~mislabelled_mask].copy()

    df_mapped["category"] = df_mapped["intent"].map(BITEXT_INTENT_MAP)
    df_mapped["raw_text"] = df_mapped["instruction"].astype(str)
    df_mapped["source_dataset"] = "bitext_retail_ecommerce"
    df_mapped["source_label"] = df_mapped["intent"].astype(str)

    stats = {
        "bitext_original_rows": original_rows,
        "bitext_missing_values": missing_values,
        "bitext_irrelevant_intent_rows_removed": irrelevant_removed,
        "bitext_mapped_before_mislabel_filter": mapped_before_mislabel,
        "bitext_mislabelled_rows_removed": mislabelled_removed,
        "bitext_usable_before_dedup": len(df_mapped),
    }
    return df_mapped[["raw_text", "category", "source_dataset", "source_label"]], stats


def load_and_map_banking77(raw_path: Path = BANKING77_RAW_FILE) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Load selected real-world consumer queries from mteb/banking77."""
    if not raw_path.exists():
        return pd.DataFrame(columns=["raw_text", "category", "source_dataset", "source_label"]), {
            "banking77_original_rows": 0,
            "banking77_mapped_rows": 0,
        }

    df_raw = pd.read_json(raw_path, lines=True)
    original_rows = len(df_raw)
    df = df_raw.dropna(subset=["text", "label_text"]).copy()
    df_mapped = df[df["label_text"].isin(BANKING77_INTENT_MAP)].copy()
    df_mapped["category"] = df_mapped["label_text"].map(BANKING77_INTENT_MAP)
    df_mapped["raw_text"] = df_mapped["text"].astype(str)
    df_mapped["source_dataset"] = "banking77"
    df_mapped["source_label"] = df_mapped["label_text"].astype(str)

    stats = {
        "banking77_original_rows": original_rows,
        "banking77_mapped_rows": len(df_mapped),
    }
    return df_mapped[["raw_text", "category", "source_dataset", "source_label"]], stats


def load_and_map_tobi_tickets(raw_path: Path = TOBI_TICKETS_RAW_FILE) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load concise English technical crash/bug and login tickets from
    Tobi-Bueck/customer-support-tickets (<= 260 chars to avoid document-length bias).
    """
    if not raw_path.exists():
        return pd.DataFrame(columns=["raw_text", "category", "source_dataset", "source_label"]), {
            "tobi_original_rows": 0,
            "tobi_english_rows": 0,
            "tobi_mapped_rows": 0,
        }

    df_raw = pd.read_csv(raw_path)
    original_rows = len(df_raw)
    en = df_raw[df_raw["language"] == "en"].dropna(subset=["body"]).copy()
    en["body_str"] = en["body"].astype(str).str.strip()
    en_short = en[en["body_str"].str.len().between(15, 260)].copy()

    login_rows = en_short[en_short["tag_1"] == "Login"].copy()
    login_rows["category"] = "Login"
    login_rows["source_label"] = "tag_Login"

    crash_rows = en_short[en_short["tag_1"] == "Crash"].copy()
    crash_rows["category"] = "Technical"
    crash_rows["source_label"] = "tag_Crash"

    bug_rows = en_short[
        (en_short["tag_1"] == "Bug")
        & en_short["body_str"].str.contains(_TECH_BUG_RE, regex=True)
    ].copy()
    bug_rows["category"] = "Technical"
    bug_rows["source_label"] = "tag_Bug"

    combined = pd.concat([login_rows, crash_rows, bug_rows], ignore_index=True)
    combined["raw_text"] = combined["body_str"]
    combined["source_dataset"] = "tobi_support_tickets"

    stats = {
        "tobi_original_rows": original_rows,
        "tobi_english_rows": len(en),
        "tobi_mapped_rows": len(combined),
    }
    return combined[["raw_text", "category", "source_dataset", "source_label"]], stats


def prepare_dataset(
    include_supplementary: bool = True,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, Any]:
    """Run end-to-end dataset preparation, cleaning, deduplication, and stratified splitting."""
    output_dir.mkdir(parents=True, exist_ok=True)

    bitext_df, bitext_stats = load_and_map_bitext()
    parts = [bitext_df]
    supp_stats: Dict[str, Any] = {}

    if include_supplementary:
        b77_df, b77_stats = load_and_map_banking77()
        tobi_df, tobi_stats = load_and_map_tobi_tickets()
        parts.extend([b77_df, tobi_df])
        supp_stats.update(b77_stats)
        supp_stats.update(tobi_stats)

    combined = pd.concat(parts, ignore_index=True)
    total_before_cleaning = len(combined)

    # Apply deterministic text preprocessing
    combined["clean_text"] = combined["raw_text"].apply(lambda x: preprocess_text(x, lowercase=True))

    # Remove empty or non-informative cleaned texts (< 2 alphanumeric tokens)
    valid_mask = combined["clean_text"].str.contains(r"[a-z0-9]", regex=True) & (
        combined["clean_text"].str.split().str.len() >= 2
    )
    empty_or_short_removed = int((~valid_mask).sum())
    combined = combined[valid_mask].copy()

    # Remove exact raw duplicates first
    exact_raw_dups = int(combined.duplicated(subset=["raw_text"]).sum())
    combined = combined.drop_duplicates(subset=["raw_text"], keep="first").copy()

    # Check for conflicting labels on identical normalized text (drop ambiguous conflicts)
    label_counts_per_clean = combined.groupby("clean_text")["category"].nunique()
    conflicting_texts = set(label_counts_per_clean[label_counts_per_clean > 1].index)
    conflicting_removed = int(combined["clean_text"].isin(conflicting_texts).sum())
    if conflicting_removed > 0:
        combined = combined[~combined["clean_text"].isin(conflicting_texts)].copy()

    # Remove normalized clean_text duplicates to guarantee zero train/val/test leakage
    norm_dups_removed = int(combined.duplicated(subset=["clean_text"]).sum())
    combined = combined.drop_duplicates(subset=["clean_text"], keep="first").copy()

    # Map numeric label id
    combined["label_id"] = combined["category"].map(LABEL_TO_ID)
    combined = combined.reset_index(drop=True)

    # Stratified 80 / 10 / 10 split (stratify by category + source_dataset when >= 20 samples, else category)
    strat_key = combined["category"] + "__" + combined["source_dataset"]
    rare_strata = strat_key.value_counts()
    small_strata = set(rare_strata[rare_strata < 20].index)
    combined["strat_group"] = strat_key.where(~strat_key.isin(small_strata), combined["category"])

    train_df, temp_df = train_test_split(
        combined,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=combined["strat_group"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["strat_group"],
    )

    # Leakage verification
    train_texts = set(train_df["clean_text"])
    val_texts = set(val_df["clean_text"])
    test_texts = set(test_df["clean_text"])
    train_val_overlap = len(train_texts & val_texts)
    train_test_overlap = len(train_texts & test_texts)
    val_test_overlap = len(val_texts & test_texts)
    assert train_val_overlap == 0 and train_test_overlap == 0 and val_test_overlap == 0, (
        "Data leakage detected between splits!"
    )

    cols = ["raw_text", "clean_text", "category", "label_id", "source_dataset", "source_label"]
    combined[cols].to_csv(output_dir / "cleaned_dataset.csv", index=False)
    train_df[cols].to_csv(output_dir / "train.csv", index=False)
    val_df[cols].to_csv(output_dir / "val.csv", index=False)
    test_df[cols].to_csv(output_dir / "test.csv", index=False)

    # Class distribution and imbalance metrics
    cat_counts = {cat: int((combined["category"] == cat).sum()) for cat in CATEGORIES}
    max_cls = max(cat_counts.values())
    min_cls = min(cat_counts.values())

    summary = {
        "random_seed": RANDOM_SEED,
        "categories": CATEGORIES,
        "include_supplementary": include_supplementary,
        **bitext_stats,
        **supp_stats,
        "total_mapped_before_cleaning": total_before_cleaning,
        "cleaning_operations": {
            "empty_or_too_short_removed": empty_or_short_removed,
            "exact_raw_duplicates_removed": exact_raw_dups,
            "conflicting_label_texts_removed": conflicting_removed,
            "normalized_duplicates_removed": norm_dups_removed,
        },
        "final_cleaned_dataset_size": len(combined),
        "split_sizes": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "category_counts_total": cat_counts,
        "category_counts_train": {cat: int((train_df["category"] == cat).sum()) for cat in CATEGORIES},
        "category_counts_val": {cat: int((val_df["category"] == cat).sum()) for cat in CATEGORIES},
        "category_counts_test": {cat: int((test_df["category"] == cat).sum()) for cat in CATEGORIES},
        "source_dataset_counts": {k: int(v) for k, v in combined["source_dataset"].value_counts().items()},
        "imbalance_ratio_max_to_min": round(max_cls / min_cls, 2),
        "data_leakage_overlap_checks": {
            "train_val_overlap": train_val_overlap,
            "train_test_overlap": train_test_overlap,
            "val_test_overlap": val_test_overlap,
        },
    }

    with open(output_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    summary = prepare_dataset(include_supplementary=True)
    print(json.dumps(summary, indent=2))
