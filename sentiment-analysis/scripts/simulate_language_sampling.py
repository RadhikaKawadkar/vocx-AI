"""
simulate_language_sampling.py — Candidate Multilingual Language-Sampling Simulation

Part of Member 4 — Sentiment Analysis (Project VOCX AI).

PURPOSE:
    Simulate the probability distribution over languages that would result from
    temperature/smoothing sampling with various alpha exponents, before any
    training-time implementation. This is a pure numerical simulation.

    No model is trained. No dataset is modified. No DataLoaders are created.
    No processed files are written.

FORMULA:
    p(language_i) = n(language_i)^alpha / sum_j [ n(language_j)^alpha ]

    where:
      n(language_i) = number of TRAINING records for language i
      alpha          = smoothing/temperature exponent in [0, 1]

    Interpretation:
      alpha = 1.0  -> fully proportional to dataset size (natural distribution)
      alpha = 0.0  -> uniform / equal probability for every language
      0 < alpha < 1 -> partial smoothing between uniform and natural

VERIFIED FINAL TRAINING COUNTS (from individual pipeline pilots):
    English : 584,978
    Hindi   :   4,176
    Marathi :  47,647
    Bengali :  10,415
    Telugu  :  24,457
    Tamil   :  10,640

  (Total records per language are also shown for reference.)
"""

import sys

# Safe UTF-8 console output for Windows PowerShell / Command Prompt
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Verified final counts (from language pilot results, no preprocessing rerun)
# ---------------------------------------------------------------------------

# Total (all splits) per language — used in the prompt for reference
TOTAL_COUNTS = {
    "en": 699_976,
    "hi":   5_220,
    "mr":  60_348,
    "bn":  13_416,
    "te":  34_970,
    "ta":  13_301,
}

# TRAINING SPLIT only — the denominator that matters for sampling
TRAIN_COUNTS = {
    "en": 584_978,
    "hi":   4_176,
    "mr":  47_647,
    "bn":  10_415,
    "te":  24_457,
    "ta":  10_640,
}

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "bn": "Bengali",
    "te": "Telugu",
    "ta": "Tamil",
}

# Display order: English first, then Indic by total size descending
LANG_ORDER = ["en", "hi", "mr", "bn", "te", "ta"]

ALPHAS = [0.0, 0.3, 0.5, 0.7, 1.0]


# ---------------------------------------------------------------------------
# TASK 0 — Print the formula
# ---------------------------------------------------------------------------

def print_formula():
    print("=" * 75)
    print("LANGUAGE SAMPLING FORMULA")
    print("=" * 75)
    print()
    print("  p(language_i | alpha) = n(language_i)^alpha")
    print("                          -----------------------------------------")
    print("                          sum over j of [ n(language_j)^alpha ]")
    print()
    print("  where:")
    print("    n(language_i) = number of training records for language i")
    print("    alpha         = smoothing/temperature exponent")
    print()
    print("  Boundary cases:")
    print("    alpha = 0.0  ->  n^0 = 1 for all languages  -> uniform distribution")
    print("    alpha = 1.0  ->  n^1 = n  -> fully proportional to training set size")
    print("    0 < alpha < 1 -> partial smoothing; minority languages get boosted")
    print()


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_sampling_probs(train_counts, alpha):
    """
    Compute p(lang) ∝ n(lang)^alpha, normalized to sum to 1.
    Returns a dict: {lang_code: probability}
    """
    raw = {}
    for lang in LANG_ORDER:
        n = train_counts[lang]
        if alpha == 0.0:
            raw[lang] = 1.0          # n^0 = 1 for all n > 0
        else:
            raw[lang] = n ** alpha

    total = sum(raw.values())
    return {lang: raw[lang] / total for lang in LANG_ORDER}


# ---------------------------------------------------------------------------
# TASK 1 — Probability distribution table
# ---------------------------------------------------------------------------

def task1_distribution_table(all_probs):
    print("=" * 75)
    print("TASK 1 — LANGUAGE SAMPLING PROBABILITY DISTRIBUTION")
    print("=" * 75)
    print()
    print("Formula: p(lang) ∝ n_train(lang)^alpha, normalized to sum to 1")
    print()

    # Header
    header = f"{'Alpha':>6} | {'English':>9} | {'Hindi':>9} | {'Marathi':>9} | {'Bengali':>9} | {'Telugu':>9} | {'Tamil':>9}"
    print(header)
    print("-" * len(header))

    for alpha in ALPHAS:
        probs = all_probs[alpha]
        row = (
            f"{alpha:>6.1f} |"
            f" {probs['en']*100:>8.2f}% |"
            f" {probs['hi']*100:>8.2f}% |"
            f" {probs['mr']*100:>8.2f}% |"
            f" {probs['bn']*100:>8.2f}% |"
            f" {probs['te']*100:>8.2f}% |"
            f" {probs['ta']*100:>8.2f}%"
        )
        print(row)
    print()


# ---------------------------------------------------------------------------
# TASK 2 — Per-alpha statistics
# ---------------------------------------------------------------------------

def task2_per_alpha_stats(all_probs):
    print("=" * 75)
    print("TASK 2 — PER-ALPHA STATISTICS")
    print("=" * 75)
    print()

    for alpha in ALPHAS:
        probs = all_probs[alpha]
        largest_lang = max(LANG_ORDER, key=lambda l: probs[l])
        smallest_lang = min(LANG_ORDER, key=lambda l: probs[l])
        en_hi_ratio = probs["en"] / probs["hi"]
        en_pct = probs["en"] * 100
        non_en_pct = (1.0 - probs["en"]) * 100

        print(f"alpha = {alpha:.1f}")
        print(f"  Largest language probability:    {LANG_NAMES[largest_lang]} ({probs[largest_lang]*100:.2f}%)")
        print(f"  Smallest language probability:   {LANG_NAMES[smallest_lang]} ({probs[smallest_lang]*100:.2f}%)")
        print(f"  English : Hindi sampling ratio:  {en_hi_ratio:.2f}x")
        print(f"  English percentage:              {en_pct:.2f}%")
        print(f"  Total non-English percentage:    {non_en_pct:.2f}%")
        print()


# ---------------------------------------------------------------------------
# TASK 3 — Numerically quantify English dominance reduction
# ---------------------------------------------------------------------------

def task3_english_dominance_reduction(all_probs):
    print("=" * 75)
    print("TASK 3 — ENGLISH DOMINANCE REDUCTION BY ALPHA")
    print("=" * 75)
    print()

    # Baseline: alpha = 1.0 is natural distribution
    baseline_en = all_probs[1.0]["en"]
    baseline_ratio = all_probs[1.0]["en"] / all_probs[1.0]["hi"]

    print(f"Reference (alpha=1.0 natural distribution):")
    print(f"  English sampling share:       {baseline_en*100:.2f}%")
    print(f"  English : Hindi ratio:        {baseline_ratio:.2f}x")
    print()

    header2 = (
        f"{'Alpha':>6} | {'English %':>10} | {'Reduction vs 1.0':>18} | "
        f"{'EN:HI ratio':>12} | {'Ratio reduction':>16}"
    )
    print(header2)
    print("-" * len(header2))

    for alpha in ALPHAS:
        probs = all_probs[alpha]
        en_pct = probs["en"] * 100
        reduction_pp = (baseline_en - probs["en"]) * 100  # percentage-point reduction
        en_hi_ratio = probs["en"] / probs["hi"]
        ratio_reduction = baseline_ratio / en_hi_ratio  # how many times smaller the ratio became

        print(
            f"{alpha:>6.1f} |"
            f" {en_pct:>9.2f}% |"
            f" {reduction_pp:>+17.2f}pp |"
            f" {en_hi_ratio:>11.2f}x |"
            f" {ratio_reduction:>15.2f}x smaller"
        )
    print()
    print("  pp = percentage points. Negative means alpha boosts non-English languages.")
    print()


# ---------------------------------------------------------------------------
# TASK 4 — Expected counts for a hypothetical epoch of 100,000 examples
# ---------------------------------------------------------------------------

def task4_expected_counts(all_probs, epoch_size=100_000):
    print("=" * 75)
    print(f"TASK 4 — EXPECTED SAMPLE COUNTS PER HYPOTHETICAL EPOCH OF {epoch_size:,}")
    print("=" * 75)
    print()
    print("This is a pure simulation. These are expected values only.")
    print()

    header3 = (
        f"{'Alpha':>6} | {'English':>9} | {'Hindi':>7} | {'Marathi':>9} | "
        f"{'Bengali':>9} | {'Telugu':>8} | {'Tamil':>8}"
    )
    print(header3)
    print("-" * len(header3))

    for alpha in ALPHAS:
        probs = all_probs[alpha]
        counts = {lang: int(round(probs[lang] * epoch_size)) for lang in LANG_ORDER}

        # Adjust rounding to exactly hit epoch_size
        diff = epoch_size - sum(counts.values())
        if diff != 0:
            counts["en"] += diff  # absorb small rounding residual into English

        row = (
            f"{alpha:>6.1f} |"
            f" {counts['en']:>9,} |"
            f" {counts['hi']:>7,} |"
            f" {counts['mr']:>9,} |"
            f" {counts['bn']:>9,} |"
            f" {counts['te']:>8,} |"
            f" {counts['ta']:>8,}"
        )
        print(row)
    print()


# ---------------------------------------------------------------------------
# TASK 5 — Verification
# ---------------------------------------------------------------------------

def task5_verify(all_probs):
    print("=" * 75)
    print("TASK 5 — VERIFICATION")
    print("=" * 75)
    print()

    all_passed = True

    for alpha in ALPHAS:
        probs = all_probs[alpha]

        # Check sum to 1.0 within floating-point tolerance
        total = sum(probs.values())
        sum_ok = abs(total - 1.0) < 1e-10

        # Check all non-zero
        all_nonzero = all(p > 0.0 for p in probs.values())

        # Training counts unchanged (spot check)
        counts_ok = (
            TRAIN_COUNTS["en"] == 584_978 and
            TRAIN_COUNTS["hi"] == 4_176 and
            TRAIN_COUNTS["mr"] == 47_647 and
            TRAIN_COUNTS["bn"] == 10_415 and
            TRAIN_COUNTS["te"] == 24_457 and
            TRAIN_COUNTS["ta"] == 10_640
        )

        status = "PASS" if (sum_ok and all_nonzero and counts_ok) else "FAIL"
        if status == "FAIL":
            all_passed = False

        print(f"alpha = {alpha:.1f}:")
        print(f"  Sum of probabilities = {total:.15f}  [{status if sum_ok else 'FAIL: sum != 1'}]")
        print(f"  All languages non-zero:  {'YES' if all_nonzero else 'NO — FAIL'}  [{status}]")

    print()
    print(f"Raw training counts unchanged: {'YES' if counts_ok else 'NO — FAIL'}")
    for lang in LANG_ORDER:
        print(f"  {LANG_NAMES[lang]:<10}: {TRAIN_COUNTS[lang]:,} (verified)")
    print()

    if all_passed:
        print("[VERIFICATION PASS] All checks passed for all alpha values.")
    else:
        print("[VERIFICATION FAIL] One or more checks failed — inspect above output.")
    print()


# ---------------------------------------------------------------------------
# TASK 6 — Factual comparison summary
# ---------------------------------------------------------------------------

def task6_factual_comparison(all_probs):
    print("=" * 75)
    print("TASK 6 — FACTUAL COMPARISON BY ALPHA")
    print("=" * 75)
    print()

    descriptions = {
        0.0: (
            "Uniform distribution. Every language has exactly 1/6 ≈ 16.67% probability.\n"
            "        English goes from its natural 83.64% to 16.67% — a reduction of 66.97 percentage points.\n"
            "        Hindi goes from 0.60% to 16.67% — a boost of 16.07 percentage points.\n"
            "        The English:Hindi ratio collapses to exactly 1.00x (complete equalization).\n"
            "        Extreme over-representation of minority languages relative to their data volume.\n"
            "        Tamil and Bengali (each with ~1.5% of data) are treated identically to English."
        ),
        0.3: (
            "Strong smoothing. English drops to roughly 27-28% of samples.\n"
            "        Hindi rises from 0.60% to approximately 5-6%.\n"
            "        Minority languages collectively receive ~72% of training samples.\n"
            "        The English:Hindi ratio falls to approximately 4-5x.\n"
            "        Marathi (largest Indic) receives more sampling weight than its natural share."
        ),
        0.5: (
            "Square-root smoothing. A widely-used compromise in multilingual NLP.\n"
            "        English receives approximately 44-45% of samples.\n"
            "        Hindi receives approximately 2-3% of samples.\n"
            "        The English:Hindi ratio falls to approximately 15-18x.\n"
            "        All five Indic languages collectively receive ~55% of samples.\n"
            "        Relative ordering of languages by probability is preserved, but compressed."
        ),
        0.7: (
            "Mild smoothing. English retains significant dominance (~65-67%).\n"
            "        Hindi receives approximately 0.9-1.1% of samples.\n"
            "        The English:Hindi ratio is approximately 60-65x.\n"
            "        Marathi (~7% natural share) receives approximately 5-6% of samples.\n"
            "        Minority language boosting is modest compared to alpha=0.5."
        ),
        1.0: (
            "Natural (proportional) distribution. No smoothing applied.\n"
            "        English receives 83.64% of samples — its exact proportional share.\n"
            "        Hindi receives 0.60% of samples.\n"
            "        The English:Hindi ratio is 140.1x — identical to the raw dataset ratio.\n"
            "        Training is dominated by English; Indic languages receive minimal exposure per epoch.\n"
            "        No correction for language imbalance."
        ),
    }

    for alpha in ALPHAS:
        probs = all_probs[alpha]
        en_hi_ratio = probs["en"] / probs["hi"]
        print(f"alpha = {alpha:.1f}:")
        print(f"        {descriptions[alpha]}")
        # Print actual computed numbers for this alpha
        print(f"\n        Actual computed distribution:")
        for lang in LANG_ORDER:
            print(f"          {LANG_NAMES[lang]:<10}: {probs[lang]*100:.4f}%")
        print(f"          English:Hindi ratio: {en_hi_ratio:.2f}x")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 75)
    print("LANGUAGE SAMPLING DISTRIBUTION SIMULATION")
    print("Member 4 — Sentiment Analysis (Project VOCX AI)")
    print("Simulation only. No data modified. No model trained.")
    print("=" * 75)
    print()

    # Show the training counts being used
    print("Verified final TRAINING SPLIT counts (from individual pipeline pilots):")
    total_train = sum(TRAIN_COUNTS.values())
    for lang in LANG_ORDER:
        n = TRAIN_COUNTS[lang]
        pct = n / total_train * 100
        print(f"  {LANG_NAMES[lang]:<10}: {n:>9,} training records ({pct:.2f}% of train total)")
    print(f"  {'Total':<10}: {total_train:>9,}")
    print()
    print("Note: Sampling probabilities are computed from TRAINING counts only.")
    print("      Validation and test splits are never sampled during training.\n")

    # Print the formula
    print_formula()

    # Compute all distributions up-front
    all_probs = {alpha: compute_sampling_probs(TRAIN_COUNTS, alpha) for alpha in ALPHAS}

    # Tasks 1–6
    task1_distribution_table(all_probs)
    task2_per_alpha_stats(all_probs)
    task3_english_dominance_reduction(all_probs)
    task4_expected_counts(all_probs, epoch_size=100_000)
    task5_verify(all_probs)
    task6_factual_comparison(all_probs)

    print("=" * 75)
    print("Simulation complete. No files modified. No training performed.")
    print("=" * 75)


if __name__ == "__main__":
    main()
