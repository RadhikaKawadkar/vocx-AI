"""
Standalone verification suite for Member 4's predict.py inference module.
Run from sentiment-analysis/ or repository root:
  python sentiment-analysis/tests/test_predict.py
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from predict import DEFAULT_MODEL_DIR, SentimentPredictor, predict_sentiment

VALID_LABELS = {"Negative", "Neutral", "Positive"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_valid_output(result: dict) -> None:
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    assert set(result.keys()) == {"sentiment", "confidence", "probabilities"}, f"Unexpected keys: {result.keys()}"
    assert result["sentiment"] in VALID_LABELS, f"Invalid label: {result['sentiment']}"
    probs = result["probabilities"]
    assert set(probs.keys()) == VALID_LABELS, f"Invalid probability keys: {probs.keys()}"
    for label, p in probs.items():
        assert isinstance(p, float) and 0.0 <= p <= 1.0, f"Invalid prob for {label}: {p}"
    prob_sum = sum(probs.values())
    assert math.isclose(prob_sum, 1.0, abs_tol=1e-4), f"Probabilities sum to {prob_sum}, expected ~1.0"
    assert math.isclose(result["confidence"], probs[result["sentiment"]], abs_tol=1e-6), (
        f"Confidence {result['confidence']} != predicted class prob {probs[result['sentiment']]}"
    )


def run_tests() -> None:
    weights_path = DEFAULT_MODEL_DIR / "model.safetensors"
    hash_before = sha256_file(weights_path)
    print(f"[1/6] Checkpoint SHA-256 before tests: {hash_before[:16]}...")

    # Test 1: Default callable API (auto device)
    pos = predict_sentiment("The app is super fast and delivery was right on time. Loved it!")
    assert_valid_output(pos)
    assert pos["sentiment"] == "Positive", f"Expected Positive, got {pos}"
    print(f"[PASS] Positive: {pos}")

    neg = predict_sentiment("Worst customer service ever. Money got deducted and no refund received.")
    assert_valid_output(neg)
    assert neg["sentiment"] == "Negative", f"Expected Negative, got {neg}"
    print(f"[PASS] Negative: {neg}")

    neu = predict_sentiment("Product is okay-okay for the price. Neither extraordinary nor bad.")
    assert_valid_output(neu)
    assert neu["sentiment"] == "Neutral", f"Expected Neutral, got {neu}"
    print(f"[PASS] Neutral: {neu}")

    # Test 2: Short, long (>128 tokens), punctuation + emojis + HTML/URL
    short = predict_sentiment("Great!")
    assert_valid_output(short)
    print(f"[PASS] Very short ('Great!'): {short['sentiment']} ({short['confidence']})")

    long_text = " ".join(["The food quality was decent and the service was polite."] * 40)
    long_res = predict_sentiment(long_text)
    assert_valid_output(long_res)
    print(f"[PASS] Long input (>128 tokens): {long_res['sentiment']} ({long_res['confidence']})")

    emoji_text = "Loved the biryani!! 😍🔥 Check https://example.com &amp; order again!"
    emoji_res = predict_sentiment(emoji_text)
    assert_valid_output(emoji_res)
    print(f"[PASS] Punctuation/emojis/URL/HTML: {emoji_res['sentiment']} ({emoji_res['confidence']})")

    # Test 3: Empty and invalid inputs
    for bad_empty in ("", "   \n\t  ", "<br>  "):
        try:
            predict_sentiment(bad_empty)
            raise AssertionError(f"Expected ValueError for {bad_empty!r}")
        except ValueError:
            pass
    print("[PASS] Empty/whitespace/HTML-only inputs raise ValueError")

    for bad_type in (None, 123, ["hello"]):
        try:
            predict_sentiment(bad_type)  # type: ignore[arg-type]
            raise AssertionError(f"Expected TypeError for {bad_type!r}")
        except TypeError:
            pass
    print("[PASS] Non-string inputs raise TypeError")

    # Test 4: Explicit CPU inference compatibility
    cpu_predictor = SentimentPredictor(device="cpu")
    cpu_res = cpu_predictor.predict("Clean rooms and courteous staff.")
    assert_valid_output(cpu_res)
    assert cpu_res["sentiment"] == "Positive", f"Expected Positive on CPU, got {cpu_res}"
    print(f"[PASS] Explicit CPU inference: {cpu_res}")

    # Test 5: Determinism
    repeat = predict_sentiment("The app is super fast and delivery was right on time. Loved it!")
    assert repeat == pos, f"Non-deterministic output: {repeat} vs {pos}"
    print("[PASS] Deterministic repeated inference")

    # Test 6: Model weights untouched
    hash_after = sha256_file(weights_path)
    assert hash_before == hash_after, "Model weights hash changed!"
    print(f"[PASS] Checkpoint SHA-256 unchanged: {hash_after[:16]}...")
    print("\nALL STANDALONE INFERENCE TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
