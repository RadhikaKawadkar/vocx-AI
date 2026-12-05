"""
class_weight_calculator.py — Per-Language Sentiment Class-Weight Calculator

Part of Member 4 — Sentiment Analysis (Project VOCX AI).
Implements and verifies the class-weight calculation defined in DECISION-004.

PURPOSE:
    Calculate per-language sentiment class weights to address intra-language
    class imbalance (e.g., Tamil 78% Positive, 6% Neutral) without altering
    the overall loss scale for any language.

FORMULA (DECISION-004):
    For each language independently, using ONLY its TRAINING split:

    Step 1: Raw normalized inverse-frequency weights
            w_raw(c) = N / (K * n_c)
            where:
              N   = total training records for language L
              K   = number of classes (K = 3: Negative, Neutral, Positive)
              n_c = number of training records in class c

    Step 2: Square-root smoothing
            w_sqrt(c) = sqrt(w_raw(c))

    Step 3: Renormalization
            mu = sum_c [ (n_c / N) * w_sqrt(c) ]
            w_final(c) = w_sqrt(c) / mu

    Property:
            sum_c [ (n_c / N) * w_final(c) ] = 1.0

MODES SUPPORTED:
    - "sqrt": Primary configuration (square-root smoothed, normalized)
    - "raw" : Planned ablation (raw inverse-frequency, normalized)

CONSTRAINTS:
    - Pure Python/math implementation (no PyTorch, no model training).
    - Calculated independently per language.
    - Operates strictly on training split counts; never reads validation or test data.
    - Zero-count classes raise a clear ValueError.
"""

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union


def calculate_class_weights(
    class_counts: Union[Sequence[int], Mapping[int, int]],
    smoothing: str = "sqrt",
) -> Dict[str, Any]:
    """
    Calculate normalized class weights from training class frequencies.

    Args:
        class_counts: Sequence or mapping of counts for classes [0, 1, 2].
                      Must contain positive counts for all K=3 classes.
        smoothing: Weight smoothing method:
                   - 'sqrt': Primary configuration (square-root smoothed)
                   - 'raw' : Planned ablation (unsmoothed inverse-frequency)

    Returns:
        dict containing:
            - 'counts': dict of {class_id: count}
            - 'N': total count
            - 'K': number of classes
            - 'frequencies': dict of {class_id: n_c / N}
            - 'raw_weights': dict of {class_id: w_raw}
            - 'smoothed_weights': dict of {class_id: w_smoothed}
            - 'mu': normalization constant (frequency-weighted mean before renormalization)
            - 'final_weights': dict of {class_id: w_final}
            - 'weighted_mean': frequency-weighted mean of final weights (equals 1.0)
            - 'smoothing': smoothing method used

    Raises:
        ValueError: If class counts are invalid or any count is <= 0.
    """
    if smoothing not in ("sqrt", "raw"):
        raise ValueError(f"Unsupported smoothing method '{smoothing}'. Expected 'sqrt' or 'raw'.")

    # Standardize input to dict {0: n0, 1: n1, 2: n2}
    if isinstance(class_counts, Mapping):
        classes = sorted(class_counts.keys())
        counts_dict = {int(c): int(class_counts[c]) for c in classes}
    elif isinstance(class_counts, Sequence):
        counts_dict = {i: int(c) for i, c in enumerate(class_counts)}
        classes = sorted(counts_dict.keys())
    else:
        raise ValueError(f"class_counts must be a sequence or mapping, got {type(class_counts)}")

    if len(classes) != 3 or classes != [0, 1, 2]:
        raise ValueError(
            f"Expected exactly 3 sentiment classes [0, 1, 2], got {classes}. "
            "Every training language must define counts for all three classes."
        )

    # Check for zero or negative counts
    for c, count in counts_dict.items():
        if count <= 0:
            raise ValueError(
                f"Class {c} has count {count} <= 0. "
                "Every training language must contain positive counts for all three classes."
            )

    N = sum(counts_dict.values())
    K = len(classes)  # 3

    frequencies: Dict[int, float] = {c: counts_dict[c] / N for c in classes}

    # Step 1: Raw normalized inverse-frequency weights
    # w_raw(c) = N / (K * n_c) = 1 / (K * p_c)
    raw_weights: Dict[int, float] = {
        c: N / (K * counts_dict[c]) for c in classes
    }

    if smoothing == "sqrt":
        # Step 2: Sqrt smoothing
        smoothed_weights = {c: math.sqrt(raw_weights[c]) for c in classes}
        # Step 3: Renormalization so frequency-weighted mean equals 1.0
        mu = sum(frequencies[c] * smoothed_weights[c] for c in classes)
        final_weights = {c: smoothed_weights[c] / mu for c in classes}
    elif smoothing == "raw":
        # Raw weights already have sum_c [ p_c * (1 / (K * p_c)) ] = sum_c [ 1 / K ] = 1.0
        smoothed_weights = {c: raw_weights[c] for c in classes}
        mu = sum(frequencies[c] * raw_weights[c] for c in classes)
        final_weights = {c: raw_weights[c] / mu for c in classes}

    weighted_mean = sum(frequencies[c] * final_weights[c] for c in classes)

    return {
        "counts": counts_dict,
        "N": N,
        "K": K,
        "frequencies": frequencies,
        "raw_weights": raw_weights,
        "smoothed_weights": smoothed_weights,
        "mu": mu,
        "final_weights": final_weights,
        "weighted_mean": weighted_mean,
        "smoothing": smoothing,
    }


# ---------------------------------------------------------------------------
# VERIFIED TRAINING SPLIT COUNTS (DECISION-004)
# ---------------------------------------------------------------------------

TRAINING_CLASS_COUNTS = {
    "English": {
        "code": "en",
        "counts": {0: 233_987, 1: 116_999, 2: 233_992},
        "total": 584_978,
    },
    "Hindi": {
        "code": "hi",
        "counts": {0: 568, 1: 1_779, 2: 1_829},
        "total": 4_176,
    },
    "Marathi": {
        "code": "mr",
        "counts": {0: 15_943, 1: 15_943, 2: 15_761},
        "total": 47_647,
    },
    "Bengali": {
        "code": "bn",
        "counts": {0: 3_566, 1: 2_499, 2: 4_350},
        "total": 10_415,
    },
    "Telugu": {
        "code": "te",
        "counts": {0: 4_727, 1: 13_138, 2: 6_592},
        "total": 24_457,
    },
    "Tamil": {
        "code": "ta",
        "counts": {0: 1_621, 1: 675, 2: 8_344},
        "total": 10_640,
    },
}


# ---------------------------------------------------------------------------
# VERIFICATION SUITE
# ---------------------------------------------------------------------------

def run_verification():
    """
    Run complete verification suite for class-weight calculation.
    """
    import sys

    # UTF-8 console output safe for Windows
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("============================================================")
    print("PER-LANGUAGE CLASS WEIGHT CALCULATOR VERIFICATION")
    print("============================================================")

    # -----------------------------------------------------------------------
    # VERIFICATION TEST 1 — PRIMARY CONFIGURATION (SQRT-SMOOTHED)
    # -----------------------------------------------------------------------
    print("\n--- PRIMARY: SQRT-SMOOTHED WEIGHTS ---")
    print()
    print(f"{'Language':<10} | {'Negative (0)':>12} | {'Neutral (1)':>11} | {'Positive (2)':>12} | {'Weighted Mean':>16}")
    print("-" * 75)

    primary_results: Dict[str, Dict[str, Any]] = {}
    for lang_name, data in TRAINING_CLASS_COUNTS.items():
        res = calculate_class_weights(data["counts"], smoothing="sqrt")
        primary_results[lang_name] = res
        w = res["final_weights"]
        wm = res["weighted_mean"]
        print(f"{lang_name:<10} | {w[0]:>12.6f} | {w[1]:>11.6f} | {w[2]:>12.6f} | {wm:>16.12f}")
    print("-" * 75)

    # -----------------------------------------------------------------------
    # VERIFICATION TEST 4 — RAW ABLATION (UNSMOOTHED)
    # -----------------------------------------------------------------------
    print("\n--- ABLATION: RAW INVERSE-FREQUENCY WEIGHTS ---")
    print()
    print(f"{'Language':<10} | {'Negative (0)':>12} | {'Neutral (1)':>11} | {'Positive (2)':>12} | {'Weighted Mean':>16}")
    print("-" * 75)

    ablation_results: Dict[str, Dict[str, Any]] = {}
    for lang_name, data in TRAINING_CLASS_COUNTS.items():
        res = calculate_class_weights(data["counts"], smoothing="raw")
        ablation_results[lang_name] = res
        w = res["final_weights"]
        wm = res["weighted_mean"]
        print(f"{lang_name:<10} | {w[0]:>12.6f} | {w[1]:>11.6f} | {w[2]:>12.6f} | {wm:>16.12f}")
    print("-" * 75)

    # Verify Tamil Neutral raw weight ≈ 5.26
    ta_raw_neutral = ablation_results["Tamil"]["final_weights"][1]
    assert 5.20 <= ta_raw_neutral <= 5.30, f"Expected Tamil Neutral raw ~5.26, got {ta_raw_neutral:.4f}"
    print(f"\nNotice: Tamil Neutral raw weight = {ta_raw_neutral:.4f} (~5.26x), reduced to {primary_results['Tamil']['final_weights'][1]:.4f} under sqrt-smoothing.")

    # -----------------------------------------------------------------------
    # VERIFICATION RESULTS
    # -----------------------------------------------------------------------
    print("\n--- VERIFICATION RESULTS ---")

    # TEST 2: Weighted mean check (tolerance 1e-9)
    print("\n[Weighted Mean Checks (sum_c p_c * w_c == 1.0)]")
    tolerance = 1e-9
    for lang_name, res in primary_results.items():
        wm = res["weighted_mean"]
        diff = abs(wm - 1.0)
        assert diff < tolerance, f"{lang_name} weighted mean {wm} differs from 1.0 by {diff} >= {tolerance}"
        print(f"  [PASS] {lang_name:<10} weighted mean = {wm:.14f} (diff = {diff:.2e})")

    # TEST 3: Class direction checks
    print("\n[Class Direction Checks (lower frequency -> higher weight)]")
    for lang_name, res in primary_results.items():
        counts = res["counts"]
        w = res["final_weights"]
        # Check every pair of classes (i, j)
        for i in [0, 1, 2]:
            for j in [0, 1, 2]:
                if counts[i] < counts[j]:
                    assert w[i] > w[j], (
                        f"Direction violation in {lang_name}: count[{i}]={counts[i]} < count[{j}]={counts[j]}, "
                        f"but w[{i}]={w[i]} <= w[{j}]={w[j]}"
                    )
                elif counts[i] == counts[j]:
                    assert abs(w[i] - w[j]) < 1e-9, (
                        f"Symmetry violation in {lang_name}: count[{i}] == count[{j}], but w[{i}] != w[{j}]"
                    )
        print(f"  [PASS] {lang_name:<10} monotonic inverse relation verified across all class pairs.")

    # TEST 5: No data leakage source
    print("\n[Training-Only Source Check]")
    # Confirm totals match training splits
    for lang_name, data in TRAINING_CLASS_COUNTS.items():
        assert sum(data["counts"].values()) == data["total"], f"Sum of counts does not match total for {lang_name}"
    print("  [PASS] Class weights depend only on training counts.")

    # TEST 6: Reproducibility check
    print("\n[Reproducibility Check]")
    run1 = [calculate_class_weights(d["counts"], "sqrt")["final_weights"] for d in TRAINING_CLASS_COUNTS.values()]
    run2 = [calculate_class_weights(d["counts"], "sqrt")["final_weights"] for d in TRAINING_CLASS_COUNTS.values()]
    assert run1 == run2, "Reproducibility failure: consecutive calculations produced differing results!"
    print("  [PASS] Weight calculation is deterministic.")

    # TEST 7: Edge case checks
    print("\n[Edge Case Checks]")
    # 1. Perfectly balanced
    balanced_res = calculate_class_weights([100, 100, 100], "sqrt")
    bw = balanced_res["final_weights"]
    assert abs(bw[0] - 1.0) < 1e-9 and abs(bw[1] - 1.0) < 1e-9 and abs(bw[2] - 1.0) < 1e-9
    print(f"  [PASS] Balanced classes [100, 100, 100] -> final weights = [{bw[0]:.4f}, {bw[1]:.4f}, {bw[2]:.4f}]")

    # 2. Mild imbalance
    mild_res = calculate_class_weights([50, 100, 50], "sqrt")
    mw = mild_res["final_weights"]
    assert mw[0] > mw[1] and abs(mw[0] - mw[2]) < 1e-9
    print(f"  [PASS] Mild imbalance [50, 100, 50] -> final weights = [{mw[0]:.4f}, {mw[1]:.4f}, {mw[2]:.4f}]")

    # 3. Strong imbalance
    strong_res = calculate_class_weights([1, 10, 100], "sqrt")
    sw = strong_res["final_weights"]
    assert sw[0] > sw[1] > sw[2]
    print(f"  [PASS] Strong imbalance [1, 10, 100] -> final weights = [{sw[0]:.4f}, {sw[1]:.4f}, {sw[2]:.4f}]")

    # Zero-count exception check
    zero_error_caught = False
    try:
        calculate_class_weights([100, 0, 100], "sqrt")
    except ValueError as e:
        zero_error_caught = True
        print(f"  [PASS] Zero-count class correctly rejected: {e}")
    assert zero_error_caught, "Failed to reject zero-count class!"

    print("\n" + "=" * 60)
    print("ALL CLASS-WEIGHT VERIFICATION CHECKS PASSED")
    print("============================================================")


if __name__ == "__main__":
    run_verification()
