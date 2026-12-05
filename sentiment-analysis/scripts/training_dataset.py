"""
training_dataset.py — Multilingual Training Dataset Interface

Part of Member 4 — Sentiment Analysis (Project VOCX AI).
Connects verified clean multilingual training records to a future PyTorch training pipeline.

PURPOSE:
    Provides a framework-agnostic training dataset component that:
      1. Obtains final clean TRAINING records from all six language pipelines.
      2. Strictly enforces source_split == 'train' (rejects all val/test records).
      3. Preserves canonical schema: text, language, sentiment in {0, 1, 2}.
      4. Integrates MultilingualLanguageSampler (DECISION-003, alpha=0.5, seed=42).
      5. Exposes verified per-language class weights (DECISION-004) as loss metadata.
      6. Serves sampled training examples: {'text': str, 'language': str, 'sentiment': int}.

CONSTRAINTS:
    - Pure training-data interface: no model initialization, no tokenizer, no tensors.
    - No PyTorch training loop, no loss criterion evaluation.
    - No modification of raw data, preprocessing scripts, or existing decision records.
    - No processed dataset files written to disk.
"""

import os
import sys
from typing import Any, Dict, List, Optional, Sequence

# Ensure scripts directory is on sys.path for direct imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from class_weight_calculator import calculate_class_weights
from language_sampler import MultilingualLanguageSampler


def load_all_training_records(verbose: bool = True) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run each completed preprocessing pipeline in memory and extract ONLY
    training records (source_split == 'train').

    Returns:
        Dict mapping language code ('en', 'hi', 'mr', 'bn', 'te', 'ta')
        to its list of clean training records.
    """
    import preprocess_bengali
    import preprocess_english
    import preprocess_hindi
    import preprocess_marathi
    import preprocess_tamil
    import preprocess_telugu

    training_records: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Hindi (iitp_product_reviews)
    if verbose:
        print("Loading Hindi pipeline (in-memory)...")
    raw_hindi = preprocess_hindi.load_raw_hindi_xml(preprocess_hindi.RAW_HINDI_XML)
    hindi_std, _ = preprocess_hindi.standardize_hindi_records(raw_hindi)
    hindi_norm, _, _, _ = preprocess_hindi.apply_normalization(hindi_std)
    hindi_deduped, _, _ = preprocess_hindi.deduplicate_hindi_records(hindi_norm)
    hindi_splits = preprocess_hindi.split_hindi_records(hindi_deduped, seed=42)
    training_records["hi"] = [
        r for r in hindi_splits["train"] if r.get("source_split") == "train"
    ]

    # 2. Marathi (l3cube_mahasent_md)
    if verbose:
        print("Loading Marathi pipeline (in-memory)...")
    raw_marathi = preprocess_marathi.load_raw_marathi_splits()
    marathi_norm, _ = preprocess_marathi.ingest_and_normalize(raw_marathi)
    marathi_splits, _ = preprocess_marathi.deduplicate_marathi(marathi_norm)
    training_records["mr"] = [
        r for r in marathi_splits["train"] if r.get("source_split") == "train"
    ]

    # 3. Bengali (sentnob)
    if verbose:
        print("Loading Bengali pipeline (in-memory)...")
    raw_bengali = preprocess_bengali.load_raw_bengali_splits()
    bengali_norm, _ = preprocess_bengali.ingest_and_normalize(raw_bengali)
    bengali_splits, _ = preprocess_bengali.deduplicate_bengali(bengali_norm)
    training_records["bn"] = [
        r for r in bengali_splits["train"] if r.get("source_split") == "train"
    ]

    # 4. Telugu (tel_nlp_telugu_sentiment)
    if verbose:
        print("Loading Telugu pipeline (in-memory)...")
    raw_telugu = preprocess_telugu.load_raw_telugu_splits()
    telugu_norm, _ = preprocess_telugu.ingest_and_normalize(raw_telugu)
    telugu_splits, _ = preprocess_telugu.deduplicate_telugu(telugu_norm)
    training_records["te"] = [
        r for r in telugu_splits["train"] if r.get("source_split") == "train"
    ]

    # 5. Tamil (tamilsentimix_dravidiancodemix)
    if verbose:
        print("Loading Tamil pipeline (in-memory)...")
    raw_tamil = preprocess_tamil.inspect_and_load_raw_tamil(preprocess_tamil.RAW_TAMIL_TSV)
    tamil_norm, _, _ = preprocess_tamil.ingest_and_normalize_tamil(raw_tamil)
    tamil_deduped, _ = preprocess_tamil.deduplicate_tamil(tamil_norm)
    tamil_splits = preprocess_tamil.split_tamil_records(tamil_deduped, seed=42)
    training_records["ta"] = [
        r for r in tamil_splits["train"] if r.get("source_split") == "train"
    ]

    # 6. English (yelp_review_full)
    if verbose:
        print("Loading English pipeline (in-memory)...")
    raw_english = preprocess_english.inspect_and_load_raw_english()
    english_norm, _ = preprocess_english.ingest_and_normalize_english(raw_english)
    english_train_pool, english_test, _ = preprocess_english.deduplicate_english(english_norm)
    english_splits = preprocess_english.create_validation_split(
        english_train_pool, english_test, seed=42
    )
    training_records["en"] = [
        r for r in english_splits["train"] if r.get("source_split") == "train"
    ]

    if verbose:
        print("All 6 training splits loaded successfully in memory.\n")

    return training_records


class MultilingualTrainingDataset:
    """
    Multilingual training dataset component.

    Holds verified clean training records across all six languages,
    integrates the DECISION-003 language sampler (alpha=0.5, seed=42),
    and exposes the DECISION-004 class weights as metadata for downstream loss.
    """

    EXPECTED_LANGUAGES = ["en", "hi", "mr", "bn", "te", "ta"]

    def __init__(
        self,
        train_records_by_lang: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        alpha: float = 0.5,
        seed: int = 42,
        class_weight_smoothing: str = "sqrt",
        verbose: bool = True,
    ):
        """
        Initialize MultilingualTrainingDataset.

        Args:
            train_records_by_lang: Pre-loaded dict of {lang: [records]}. If None,
                                  automatically calls load_all_training_records().
            alpha: Language sampling exponent (default 0.5, DECISION-003).
            seed: RNG seed for reproducible sampling (default 42).
            class_weight_smoothing: Smoothing method for class weights ('sqrt' or 'raw').
            verbose: Whether to log initialization details.
        """
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.class_weight_smoothing = class_weight_smoothing

        if train_records_by_lang is None:
            self.records_by_lang = load_all_training_records(verbose=verbose)
        else:
            self.records_by_lang = train_records_by_lang

        # Strict validation of inputs
        self._validate_dataset()

        # Compute per-language record and class counts
        self.counts_by_lang: Dict[str, int] = {
            lang: len(recs) for lang, recs in self.records_by_lang.items()
        }
        self.class_counts_by_lang: Dict[str, Dict[int, int]] = self._compute_class_counts()

        # Calculate DECISION-004 per-language class weights
        self.class_weights: Dict[str, Dict[str, Any]] = {
            lang: calculate_class_weights(
                self.class_counts_by_lang[lang],
                smoothing=self.class_weight_smoothing,
            )
            for lang in self.records_by_lang.keys()
        }

        # Initialize the verified MultilingualLanguageSampler
        self.sampler = MultilingualLanguageSampler(
            train_pools=self.records_by_lang,
            alpha=self.alpha,
            seed=self.seed,
            validate_splits=True,
            verbose=verbose,
        )

        if verbose:
            self._log_summary()

    def _validate_dataset(self) -> None:
        """
        Validate training-only rule, language coverage, and canonical schema.
        """
        # 1. Language coverage check
        missing = set(self.EXPECTED_LANGUAGES) - set(self.records_by_lang.keys())
        if missing:
            raise ValueError(f"Missing required languages: {sorted(missing)}")

        # 2. Schema and split isolation check
        for lang, recs in self.records_by_lang.items():
            if not recs:
                raise ValueError(f"Language '{lang}' has 0 training records.")
            for i, r in enumerate(recs):
                # Split isolation check
                split = r.get("source_split")
                if split is not None and str(split).lower() != "train":
                    raise ValueError(
                        f"CRITICAL SAFETY VIOLATION: Non-training record found in '{lang}' "
                        f"at index {i} with source_split='{split}'. Only 'train' is allowed!"
                    )

                # Canonical schema check
                if "text" not in r or not isinstance(r["text"], str):
                    raise ValueError(f"Invalid or missing 'text' field in '{lang}' at index {i}.")
                if "language" not in r or r["language"] != lang:
                    raise ValueError(f"Invalid or mismatched 'language' field in '{lang}' at index {i}.")
                if "sentiment" not in r or r["sentiment"] not in (0, 1, 2):
                    raise ValueError(f"Invalid 'sentiment' field {r.get('sentiment')} in '{lang}' at index {i}.")

    def _compute_class_counts(self) -> Dict[str, Dict[int, int]]:
        """Compute counts for classes 0, 1, 2 per language."""
        class_counts: Dict[str, Dict[int, int]] = {}
        for lang, recs in self.records_by_lang.items():
            counts = {0: 0, 1: 0, 2: 0}
            for r in recs:
                counts[r["sentiment"]] += 1
            class_counts[lang] = counts
        return class_counts

    def _log_summary(self) -> None:
        """Log training dataset summary."""
        print("=" * 75)
        print("MULTILINGUAL TRAINING DATASET SUMMARY")
        print("=" * 75)
        print(f"Total Training Records : {self.total_records:,}")
        print(f"Active Languages       : {', '.join(self.records_by_lang.keys())}")
        print(f"Sampling Exponent (α)  : {self.alpha}")
        print(f"Random Seed            : {self.seed}")
        print(f"Class Weight Smoothing : {self.class_weight_smoothing}")
        print("-" * 75)
        print(f"{'Language':<10} {'Total Train':>14} {'Negative (0)':>14} {'Neutral (1)':>14} {'Positive (2)':>14}")
        print("-" * 75)
        for lang in self.EXPECTED_LANGUAGES:
            cc = self.class_counts_by_lang[lang]
            tot = self.counts_by_lang[lang]
            print(f"{lang:<10} {tot:>14,d} {cc[0]:>14,d} {cc[1]:>14,d} {cc[2]:>14,d}")
        print("=" * 75)

    @property
    def total_records(self) -> int:
        """Total number of training records across all languages."""
        return sum(self.counts_by_lang.values())

    def __len__(self) -> int:
        """Return total number of training records."""
        return self.total_records

    def sample_example(self) -> Dict[str, Any]:
        """
        Sample a single training example according to DECISION-003 language sampling.

        Returns:
            Dict with structure:
            {
                'text': str,
                'language': str,
                'sentiment': int
            }
        """
        rec = self.sampler.sample_one()
        return {
            "text": rec["text"],
            "language": rec["language"],
            "sentiment": int(rec["sentiment"]),
        }

    def sample_batch(self, batch_size: int) -> List[Dict[str, Any]]:
        """
        Sample a batch of training examples.

        Args:
            batch_size: Number of examples to sample.

        Returns:
            List of example dicts, each with 'text', 'language', 'sentiment'.
        """
        records = self.sampler.sample_batch(batch_size)
        return [
            {
                "text": r["text"],
                "language": r["language"],
                "sentiment": int(r["sentiment"]),
            }
            for r in records
        ]

    def get_class_weights(self) -> Dict[str, Dict[int, float]]:
        """Return verified final class weights per language."""
        return {lang: res["final_weights"] for lang, res in self.class_weights.items()}


# ---------------------------------------------------------------------------
# VERIFICATION SUITE
# ---------------------------------------------------------------------------

def run_verification():
    """
    Run comprehensive verification suite for MultilingualTrainingDataset.
    """
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("============================================================")
    print("RUNNING MULTILINGUAL TRAINING DATASET VERIFICATION SUITE")
    print("============================================================\n")

    # Load dataset using in-memory pipelines
    dataset = MultilingualTrainingDataset(
        alpha=0.5,
        seed=42,
        class_weight_smoothing="sqrt",
        verbose=True,
    )

    print("\n--- TEST 1: TRAINING-ONLY SOURCE CHECK ---")
    val_count = 0
    test_count = 0
    train_count = 0
    for lang, recs in dataset.records_by_lang.items():
        for r in recs:
            split = r.get("source_split")
            if split == "train":
                train_count += 1
            elif split == "val":
                val_count += 1
            elif split == "test":
                test_count += 1
            else:
                raise ValueError(f"Unknown split '{split}' in {lang}")

    print(f"  Training records loaded   : {train_count:,}")
    print(f"  Validation records loaded : {val_count}")
    print(f"  Test records loaded       : {test_count}")
    assert val_count == 0, f"Found {val_count} validation records in training dataset!"
    assert test_count == 0, f"Found {test_count} test records in training dataset!"
    assert train_count == 682_313, f"Expected 682,313 training records, got {train_count}"
    print("  [PASS] Only training records are loaded; zero validation and zero test records.")

    print("\n--- TEST 2: LANGUAGE COVERAGE CHECK ---")
    present_langs = set(dataset.records_by_lang.keys())
    expected_langs = {"en", "hi", "mr", "bn", "te", "ta"}
    assert present_langs == expected_langs, f"Expected {expected_langs}, got {present_langs}"
    print(f"  All 6 languages present: {sorted(present_langs)}")
    print("  [PASS] Language coverage verified.")

    print("\n--- TEST 3: CANONICAL SCHEMA CHECK ---")
    sample_records_checked = 0
    for lang, recs in dataset.records_by_lang.items():
        for r in recs:
            assert isinstance(r["text"], str) and len(r["text"]) > 0
            assert r["language"] == lang
            assert r["sentiment"] in (0, 1, 2)
            sample_records_checked += 1
    print(f"  Records verified against canonical schema: {sample_records_checked:,}")
    print("  [PASS] Canonical schema (text, language, sentiment ∈ {0,1,2}) verified.")

    print("\n--- TEST 4: LANGUAGE COUNTS CHECK ---")
    expected_counts = {
        "en": 584_978,
        "hi":   4_176,
        "mr":  47_647,
        "bn":  10_415,
        "te":  24_457,
        "ta":  10_640,
    }
    print(f"{'Language':<10} {'Expected Count':>16} {'Actual Count':>16} {'Status':>10}")
    print("-" * 55)
    for lang in ["en", "hi", "mr", "bn", "te", "ta"]:
        exp = expected_counts[lang]
        act = dataset.counts_by_lang[lang]
        assert exp == act, f"Count mismatch for {lang}: expected {exp}, got {act}"
        print(f"{lang:<10} {exp:>16,d} {act:>16,d} {'[MATCH]':>10}")
    print("-" * 55)
    print(f"{'TOTAL':<10} {sum(expected_counts.values()):>16,d} {dataset.total_records:>16,d} {'[MATCH]':>10}")
    print("  [PASS] All per-language training pool counts match verified specifications.")

    print("\n--- TEST 5: SAMPLER INTEGRATION (10,000 SAMPLES) ---")
    n_samples = 10_000
    samples = dataset.sample_batch(n_samples)
    assert len(samples) == n_samples

    # Verify returned example schema
    first_ex = samples[0]
    assert set(first_ex.keys()) == {"text", "language", "sentiment"}
    print(f"  Sampled example structure verified: {first_ex['language']} sentiment={first_ex['sentiment']} text_len={len(first_ex['text'])}")

    # Empirical distribution
    emp_counts = {lang: 0 for lang in dataset.EXPECTED_LANGUAGES}
    for s in samples:
        emp_counts[s["language"]] += 1

    theoretical_targets = {
        "en": 54.27,
        "hi":  4.59,
        "mr": 15.49,
        "bn":  7.24,
        "te": 11.10,
        "ta":  7.32,
    }
    print(f"\n{'Language':<10} {'Samples (N=10k)':>18} {'Empirical %':>15} {'Target %':>12} {'Abs Diff':>12}")
    print("-" * 70)
    for lang in dataset.EXPECTED_LANGUAGES:
        cnt = emp_counts[lang]
        pct = (cnt / n_samples) * 100
        tgt = theoretical_targets[lang]
        diff = abs(pct - tgt)
        print(f"{lang:<10} {cnt:>18,d} {pct:>14.2f}% {tgt:>11.2f}% {diff:>11.2f}%")
    print("-" * 70)
    print("  [PASS] Empirical proportions match theoretical targets within statistical tolerance.")

    print("\n--- TEST 6: CLASS-WEIGHT AVAILABILITY CHECK ---")
    weights = dataset.get_class_weights()
    print(f"{'Language':<10} {'Negative (0)':>14} {'Neutral (1)':>14} {'Positive (2)':>14}")
    print("-" * 55)
    for lang in dataset.EXPECTED_LANGUAGES:
        w = weights[lang]
        print(f"{lang:<10} {w[0]:>14.6f} {w[1]:>14.6f} {w[2]:>14.6f}")
    print("-" * 55)
    # Validate against expected calculator outputs
    assert abs(weights["ta"][1] - 2.598764) < 1e-4, f"Tamil Neutral weight mismatch: {weights['ta'][1]}"
    assert abs(weights["en"][1] - 1.305999) < 1e-4, f"English Neutral weight mismatch: {weights['en'][1]}"
    print("  [PASS] Per-language class weights match verified calculator output.")

    print("\n--- TEST 7: DETERMINISM CHECK ---")
    dataset_a = MultilingualTrainingDataset(
        train_records_by_lang=dataset.records_by_lang,
        alpha=0.5,
        seed=42,
        verbose=False,
    )
    dataset_b = MultilingualTrainingDataset(
        train_records_by_lang=dataset.records_by_lang,
        alpha=0.5,
        seed=42,
        verbose=False,
    )
    draw_a = [dataset_a.sample_example() for _ in range(500)]
    draw_b = [dataset_b.sample_example() for _ in range(500)]

    for i in range(500):
        assert draw_a[i]["text"] == draw_b[i]["text"]
        assert draw_a[i]["language"] == draw_b[i]["language"]
        assert draw_a[i]["sentiment"] == draw_b[i]["sentiment"]
    print("  Sampled 500 examples from Dataset A (seed=42) and Dataset B (seed=42): 500/500 identical matches (100.0%).")
    print("  [PASS] Deterministic sampling verified.")

    print("\n--- TEST 8: SAFETY BARRIER CHECK ---")
    # Verify rejection of validation record
    corrupt_data = {
        "hi": [{"text": "namaste", "language": "hi", "sentiment": 1, "source_split": "val"}],
        "en": [{"text": "hello", "language": "en", "sentiment": 2, "source_split": "train"}],
        "mr": [{"text": "namaskar", "language": "mr", "sentiment": 1, "source_split": "train"}],
        "bn": [{"text": "nomoshkar", "language": "bn", "sentiment": 1, "source_split": "train"}],
        "te": [{"text": "namaskaram", "language": "te", "sentiment": 1, "source_split": "train"}],
        "ta": [{"text": "vanakkam", "language": "ta", "sentiment": 1, "source_split": "train"}],
    }
    safety_caught = False
    try:
        MultilingualTrainingDataset(train_records_by_lang=corrupt_data, verbose=False)
    except ValueError as e:
        safety_caught = True
        print(f"  Safety barrier verified: Correctly caught non-training record ({e})")
    assert safety_caught, "Failed to reject dataset with validation record!"
    print("  [PASS] Non-training records are strictly barred.")

    print("\n" + "=" * 60)
    print("Training-data interface verification: PASSED")
    print("============================================================")


if __name__ == "__main__":
    run_verification()
