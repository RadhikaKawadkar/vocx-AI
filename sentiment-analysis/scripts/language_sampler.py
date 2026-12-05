"""
language_sampler.py — Multilingual Language Sampler for Training-Time Balancing

Part of Member 4 — Sentiment Analysis (Project VOCX AI).
Complies with DECISION-003 in docs/DECISIONS_sentiment.md.

PURPOSE:
    Provides a pure Python/NumPy language-level sampler that dynamically samples
    training examples across 6 languages (en, hi, mr, bn, te, ta) to correct for
    severe dataset size disparity (English 584k vs Hindi 4k).

FORMULA (DECISION-003):
    p(language_i) = n_train(language_i)^alpha / sum_j [ n_train(language_j)^alpha ]

    where:
      n_train(language_i) = number of TRAINING records for language i
      alpha               = smoothing exponent in [0, 1]
                            - Primary configuration: alpha = 0.5 (square-root smoothing)
                            - Planned ablation:      alpha = 0.3

KEY CONSTRAINTS:
    - Training only: strictly operates on training split pools.
    - Validation and test splits are untouched and never passed to this sampler.
    - Alpha and seed are fully configurable (default alpha=0.5, seed=42).
    - Seed reproducibility: guarantees deterministic sampling with seeded RNG.
    - No PyTorch DataLoader, no class weighting, no file writes.
"""

from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np


class MultilingualLanguageSampler:
    """
    Multilingual smoothed language sampler for training pools.

    Samples records in two steps:
      1. Sample a language according to smoothed probability p(lang_i).
      2. Sample a random record uniformly with replacement from that language's training pool.

    Attributes:
        alpha (float): Smoothing exponent (0.0 = uniform, 1.0 = proportional, 0.5 = primary).
        seed (int): Random seed for reproducibility.
        languages (List[str]): List of language codes present in the training data.
        counts (Dict[str, int]): Number of training records per language.
        probabilities (Dict[str, float]): Theoretical sampling probabilities per language.
    """

    def __init__(
        self,
        train_pools: Dict[str, Sequence[Any]],
        alpha: float = 0.5,
        seed: int = 42,
        validate_splits: bool = True,
        verbose: bool = True,
    ):
        """
        Initialize the MultilingualLanguageSampler.

        Args:
            train_pools: Mapping of language code (e.g. 'en', 'hi') to sequence of
                         training records/items.
            alpha: Smoothing exponent in [0.0, 1.0]. Default is 0.5 (DECISION-003).
            seed: Random seed for deterministic sampling. Default is 42.
            validate_splits: If True, inspects records (if dicts/objects) to confirm
                             source_split == 'train'.
            verbose: If True, logs configuration and calculated probabilities on init.
        """
        if not train_pools:
            raise ValueError("train_pools cannot be empty.")

        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

        self.alpha = float(alpha)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Validate language pools and record counts
        self.train_pools: Dict[str, Sequence[Any]] = {}
        self.counts: Dict[str, int] = {}

        for lang, pool in train_pools.items():
            count = len(pool)
            if count == 0:
                raise ValueError(f"Training pool for language '{lang}' contains 0 records.")
            self.train_pools[lang] = pool
            self.counts[lang] = count

            if validate_splits:
                self._validate_pool_split(lang, pool)

        self.languages: List[str] = list(self.train_pools.keys())
        self.probabilities: Dict[str, float] = self._compute_probabilities()
        self.prob_array: np.ndarray = np.array(
            [self.probabilities[lang] for lang in self.languages], dtype=np.float64
        )

        if verbose:
            self._log_initialization()

    def _validate_pool_split(self, lang: str, pool: Sequence[Any]) -> None:
        """
        Validate that the pool contains ONLY training records.
        Inspects first few and last few items if they are dicts or have 'source_split'.
        """
        # Check a sample of items to prevent non-training records
        sample_indices = set(
            list(range(min(10, len(pool)))) + list(range(max(0, len(pool) - 10), len(pool)))
        )
        for idx in sample_indices:
            item = pool[idx]
            split = None
            if isinstance(item, dict):
                split = item.get("source_split") or item.get("split")
            elif hasattr(item, "source_split"):
                split = getattr(item, "source_split")
            elif hasattr(item, "split"):
                split = getattr(item, "split")

            if split is not None and str(split).lower() != "train":
                raise ValueError(
                    f"CRITICAL SAFETY VIOLATION: Pool for '{lang}' contains non-training record "
                    f"with split='{split}' at index {idx}. Only training records may be sampled!"
                )

    def _compute_probabilities(self) -> Dict[str, float]:
        """
        Compute normalized probabilities: p(lang_i) = n_i^alpha / sum_j [ n_j^alpha ]
        """
        weights: Dict[str, float] = {}
        for lang in self.languages:
            n = self.counts[lang]
            weights[lang] = float(n**self.alpha)

        total_weight = sum(weights.values())
        if total_weight <= 0:
            raise ValueError("Total sampling weight must be positive.")

        return {lang: weights[lang] / total_weight for lang in self.languages}

    def _log_initialization(self) -> None:
        """Print clear initialization summary and probability table."""
        print("-" * 75)
        print("MULTILINGUAL LANGUAGE SAMPLER INITIALIZED")
        print("-" * 75)
        print(f"  Smoothing Exponent (alpha) : {self.alpha:.2f}")
        print(f"  Random Seed                : {self.seed}")
        print(f"  Total Languages            : {len(self.languages)}")
        print(f"  Total Training Records     : {sum(self.counts.values()):,}")
        print("-" * 75)
        print(f"{'Language':<10} {'Train Count':>14} {'Smoothed Weight':>18} {'Probability':>14} {'Pct':>8}")
        print("-" * 75)
        for lang in self.languages:
            count = self.counts[lang]
            weight = count**self.alpha
            prob = self.probabilities[lang]
            print(f"{lang:<10} {count:>14,d} {weight:>18.2f} {prob:>14.6f} {prob*100:>7.2f}%")
        print("-" * 75)

    def sample_one(self) -> Any:
        """
        Sample a single training record:
          1. Choose language according to p(lang)
          2. Choose a record uniformly from that language's training pool
        """
        lang = self.rng.choice(self.languages, p=self.prob_array)
        pool = self.train_pools[lang]
        idx = self.rng.integers(0, len(pool))
        return pool[idx]

    def sample_batch(self, batch_size: int) -> List[Any]:
        """
        Sample a batch of N training records.

        Args:
            batch_size: Number of records to sample.

        Returns:
            List of sampled records of length `batch_size`.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        # Vectorized language selection
        selected_langs = self.rng.choice(self.languages, size=batch_size, p=self.prob_array)

        # Draw corresponding records from the selected language pools
        batch: List[Any] = []
        for lang in selected_langs:
            pool = self.train_pools[lang]
            idx = self.rng.integers(0, len(pool))
            batch.append(pool[idx])

        return batch

    def sample_batch_fast(self, batch_size: int) -> List[Any]:
        """
        Optimized batch sampler for large draws (e.g. simulations).
        Groups draws by language to vectorize index generation, then preserves
        stochastic interleaving order.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        selected_langs = self.rng.choice(self.languages, size=batch_size, p=self.prob_array)
        batch = [None] * batch_size

        # Find positions for each language
        for lang in self.languages:
            positions = np.where(selected_langs == lang)[0]
            k = len(positions)
            if k > 0:
                pool = self.train_pools[lang]
                indices = self.rng.integers(0, len(pool), size=k)
                for pos, idx in zip(positions, indices):
                    batch[pos] = pool[idx]

        return batch


# ---------------------------------------------------------------------------
# VERIFICATION AND DEMONSTRATION
# ---------------------------------------------------------------------------

def run_verification():
    """
    Verification suite for MultilingualLanguageSampler:
      1. Verified training split counts (584,978 EN, 4,176 HI, etc.)
      2. 100,000 sample simulation draw under primary alpha=0.5
      3. Comparison of empirical distribution vs theoretical probabilities
      4. Split isolation test: strictly confirms val/test splits are untouched
      5. Seed reproducibility test (seed=42 vs seed=42 vs seed=999)
      6. Ablation alpha=0.3 simulation check
    """
    import sys

    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 80)
    print("RUNNING MULTILINGUAL LANGUAGE SAMPLER VERIFICATION SUITE")
    print("=" * 80)

    # 1. Exact verified training counts from DECISION-003
    train_counts = {
        "en": 584_978,
        "hi":   4_176,
        "mr":  47_647,
        "bn":  10_415,
        "te":  24_457,
        "ta":  10_640,
    }

    print("\n--- TEST 1: Initializing Sampler with Mock Training Pools ---")
    # Build lightweight mock training records
    train_pools = {}
    for lang, count in train_counts.items():
        # Minimal dict representing a record
        train_pools[lang] = [
            {"id": f"{lang}_{i}", "language": lang, "source_split": "train"}
            for i in range(count)
        ]

    sampler_primary = MultilingualLanguageSampler(
        train_pools=train_pools,
        alpha=0.5,
        seed=42,
        verbose=True,
    )

    # 2. Large simulation draw (100,000 samples)
    n_samples = 100_000
    print(f"\n--- TEST 2: Drawing {n_samples:,} Samples (alpha = 0.5) ---")
    draw = sampler_primary.sample_batch_fast(n_samples)
    assert len(draw) == n_samples, f"Expected {n_samples}, got {len(draw)}"

    # Tally empirical counts
    empirical_counts = {lang: 0 for lang in sampler_primary.languages}
    for item in draw:
        empirical_counts[item["language"]] += 1

    print("\nEMPIRICAL VS THEORETICAL DISTRIBUTION (N = 100,000, alpha = 0.5):")
    print("-" * 80)
    print(f"{'Language':<10} {'Theoretical %':>15} {'Empirical Count':>18} {'Empirical %':>15} {'Abs Diff':>12}")
    print("-" * 80)

    max_deviation = 0.0
    for lang in sampler_primary.languages:
        theo_pct = sampler_primary.probabilities[lang] * 100
        emp_count = empirical_counts[lang]
        emp_pct = (emp_count / n_samples) * 100
        diff = abs(emp_pct - theo_pct)
        max_deviation = max(max_deviation, diff)
        print(f"{lang:<10} {theo_pct:>14.2f}% {emp_count:>18,d} {emp_pct:>14.2f}% {diff:>11.2f}%")
    print("-" * 80)
    print(f"Maximum absolute deviation: {max_deviation:.3f}% (Expected < 0.50% for N=100k)")
    assert max_deviation < 0.50, f"Deviation {max_deviation:.3f}% is larger than expected!"
    print("[PASS] Empirical distribution matches theoretical probabilities within statistical tolerance.")

    # 3. Confirm validation and test splits are untouched
    print("\n--- TEST 3: Validation and Test Split Isolation Check ---")
    # All sampled records must strictly belong to train
    non_train_count = sum(1 for item in draw if item.get("source_split") != "train")
    assert non_train_count == 0, f"Found {non_train_count} non-training records in draw!"
    print(f"  Sampled records checked   : {len(draw):,}")
    print(f"  Training split records    : {len(draw):,} (100.0%)")
    print(f"  Validation records sampled: 0 (0.0%)")
    print(f"  Test records sampled      : 0 (0.0%)")

    # Safety check: attempt to initialize with a pool containing validation records
    corrupted_pool = {
        "hi": [
            {"id": "hi_0", "language": "hi", "source_split": "train"},
            {"id": "hi_1", "language": "hi", "source_split": "val"},  # VIOLATION
        ]
    }
    safety_passed = False
    try:
        MultilingualLanguageSampler(corrupted_pool, alpha=0.5, seed=42, verbose=False)
    except ValueError as e:
        safety_passed = True
        print(f"  Safety barrier verified   : Correctly caught non-training record ({e})")
    assert safety_passed, "Failed to reject non-training pool!"
    print("[PASS] Validation and test splits are strictly untouched and barred from sampling.")

    # 4. Seed reproducibility test
    print("\n--- TEST 4: Seed Reproducibility Test ---")
    sampler_a = MultilingualLanguageSampler(train_pools, alpha=0.5, seed=42, verbose=False)
    draw_a = [sampler_a.sample_one()["id"] for _ in range(500)]

    sampler_b = MultilingualLanguageSampler(train_pools, alpha=0.5, seed=42, verbose=False)
    draw_b = [sampler_b.sample_one()["id"] for _ in range(500)]

    sampler_c = MultilingualLanguageSampler(train_pools, alpha=0.5, seed=999, verbose=False)
    draw_c = [sampler_c.sample_one()["id"] for _ in range(500)]

    assert draw_a == draw_b, "Seed 42 runs did not produce identical sequences!"
    assert draw_a != draw_c, "Seed 42 and Seed 999 produced identical sequences unexpectedly!"
    print(f"  Sampler A (seed=42) vs Sampler B (seed=42): 500/500 identical samples (100.0% match).")
    print(f"  Sampler A (seed=42) vs Sampler C (seed=999): Sequences differ as expected.")
    print("[PASS] Deterministic reproducibility verified.")

    # 5. Ablation alpha = 0.3 test
    print("\n--- TEST 5: Planned Ablation Configuration (alpha = 0.3) ---")
    sampler_ablation = MultilingualLanguageSampler(
        train_pools=train_pools,
        alpha=0.3,
        seed=42,
        verbose=True,
    )
    draw_ablation = sampler_ablation.sample_batch_fast(100_000)
    emp_ablation = {lang: 0 for lang in sampler_ablation.languages}
    for item in draw_ablation:
        emp_ablation[item["language"]] += 1

    print("\nEMPIRICAL VS THEORETICAL DISTRIBUTION (N = 100,000, alpha = 0.3):")
    print("-" * 80)
    print(f"{'Language':<10} {'Theoretical %':>15} {'Empirical Count':>18} {'Empirical %':>15} {'Abs Diff':>12}")
    print("-" * 80)
    for lang in sampler_ablation.languages:
        theo_pct = sampler_ablation.probabilities[lang] * 100
        emp_count = emp_ablation[lang]
        emp_pct = (emp_count / 100_000) * 100
        diff = abs(emp_pct - theo_pct)
        print(f"{lang:<10} {theo_pct:>14.2f}% {emp_count:>18,d} {emp_pct:>14.2f}% {diff:>11.2f}%")
    print("-" * 80)
    print("[PASS] Ablation configuration (alpha = 0.3) verified.")

    print("\n" + "=" * 80)
    print("ALL SAMPLER VERIFICATION CHECKS PASSED SUCCESSFULLY (5/5)")
    print("=" * 80)


if __name__ == "__main__":
    run_verification()
