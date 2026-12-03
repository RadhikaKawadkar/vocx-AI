"""
Unit & Behavioral Tests for the VOCX AI Category Classification Model and Preprocessing.
"""

import json
import shutil
import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from transformers import AutoTokenizer, DistilBertConfig, DistilBertForSequenceClassification

from ml.category_classification.src.config import CATEGORIES, DISTILBERT_DIR, ID_TO_LABEL, LABEL_TO_ID
from ml.category_classification.src.evaluate_models import evaluate_all
from ml.category_classification.src.predictor import CategoryClassifier
from ml.category_classification.src.preprocessing import preprocess_text, validate_review_text


@pytest.fixture(scope="module")
def classifier() -> CategoryClassifier:
    clf = CategoryClassifier()
    clf.load()
    return clf


def test_model_loaded_correctly(classifier: CategoryClassifier):
    assert classifier._loaded is True
    assert classifier.model_type in {"distilbert_fine_tuned", "tfidf_logistic_regression"}
    assert set(classifier.categories) == set(CATEGORIES)


@pytest.mark.parametrize(
    "text, expected_category",
    [
        ("I was charged twice for my order.", "Payment"),
        ("My credit card payment failed and money was deducted.", "Payment"),
        ("My package has not arrived yet.", "Delivery"),
        ("The courier lost my shipment and tracking is stuck.", "Delivery"),
        ("I requested a refund but haven't received my money.", "Refund"),
        ("I returned the defective product and want my reimbursement.", "Refund"),
        ("The application keeps crashing whenever I open it.", "Technical"),
        ("The mobile app freezes on checkout after the latest update.", "Technical"),
        ("I am unable to log into my account.", "Login"),
        ("Forgot my password and OTP is not working to sign in.", "Login"),
    ],
)
def test_core_category_predictions(classifier: CategoryClassifier, text: str, expected_category: str):
    result = classifier.predict(text)
    assert result["category"] in CATEGORIES
    assert result["primary_category"] == result["category"]
    assert result["category"] == expected_category
    assert 0.0 <= result["confidence"] <= 1.0


def test_short_reviews(classifier: CategoryClassifier):
    for text, expected in [
        ("payment failed", "Payment"),
        ("late delivery", "Delivery"),
        ("refund status", "Refund"),
        ("app crashed", "Technical"),
        ("reset password", "Login"),
    ]:
        res = classifier.predict(text)
        assert res["category"] in CATEGORIES
        assert res["category"] == expected
        assert 0.0 <= res["confidence"] <= 1.0


def test_long_review(classifier: CategoryClassifier):
    long_text = (
        "I ordered three items last week and paid using my debit card. "
        "Initially everything looked fine, however the shipment has been delayed by five days "
        "and the courier tracking page has not moved from the regional hub. "
        "Please tell me where my package is and when the delivery will arrive at my address."
    )
    res = classifier.predict(long_text)
    assert res["category"] in CATEGORIES
    assert res["category"] == "Delivery"
    assert 0.0 <= res["confidence"] <= 1.0


def test_spelling_mistakes(classifier: CategoryClassifier):
    noisy_cases = [
        ("packge nt delivred yet very late shippng", "Delivery"),
        ("appliaction crashs evry time i opn it", "Technical"),
        ("unabel to logn into my acount passwrd reset failng", "Login"),
        ("dobule chargd on my visa crd at chekout", "Payment"),
        ("still waitng fr my refnd money back", "Refund"),
    ]
    for text, expected in noisy_cases:
        res = classifier.predict(text)
        assert res["category"] in CATEGORIES
        assert res["category"] == expected


def test_punctuation_and_special_characters(classifier: CategoryClassifier):
    text = "!!! My package has NOT arrived yet ??? #delay @support https://example.com/track/123 <br/>"
    res = classifier.predict(text)
    assert res["category"] == "Delivery"
    assert 0.0 <= res["confidence"] <= 1.0


def test_ambiguous_review_returns_valid_distribution(classifier: CategoryClassifier):
    ambiguous = "My payment went through but the order crashed before confirmation, should I get a refund?"
    res = classifier.predict(ambiguous)
    assert res["category"] in CATEGORIES
    assert 0.0 <= res["confidence"] <= 1.0
    assert abs(sum(res["probabilities"].values()) - 1.0) < 0.05


@pytest.mark.parametrize("bad_input", ["", "   ", "\n\t", "!!!???", "...---..."])
def test_empty_and_punctuation_only_rejected(classifier: CategoryClassifier, bad_input: str):
    with pytest.raises(ValueError):
        classifier.predict(bad_input)


@pytest.mark.parametrize("invalid_type", [None, 12345, ["delivery"], {"text": "refund"}])
def test_invalid_input_types_rejected(classifier: CategoryClassifier, invalid_type):
    with pytest.raises(ValueError):
        validate_review_text(invalid_type)


def test_preprocessing_preserves_negations():
    cleaned = preprocess_text("I can't log in and haven't received my package yet!")
    assert "cannot" in cleaned
    assert "have not" in cleaned


def _setup_minimal_eval_fixture(tmp_path):
    proc_dir = tmp_path / "processed"
    base_dir = tmp_path / "baseline"
    dist_dir = tmp_path / "distilbert"
    final_dir = tmp_path / "final"
    comp_dir = tmp_path / "comparison"
    proc_dir.mkdir()
    base_dir.mkdir()
    dist_dir.mkdir()

    samples = [
        ("I was charged twice for my order", "Payment"),
        ("Card payment failed at checkout", "Payment"),
        ("My package has not arrived yet", "Delivery"),
        ("Courier delayed my shipment", "Delivery"),
        ("I requested a refund for my return", "Refund"),
        ("Waiting for reimbursement to arrive", "Refund"),
        ("The app keeps crashing on startup", "Technical"),
        ("Website freezes with error message", "Technical"),
        ("Unable to log into my account", "Login"),
        ("Forgot password and cannot sign in", "Login"),
    ]
    df = pd.DataFrame(
        [{"raw_text": txt, "clean_text": preprocess_text(txt), "category": cat} for txt, cat in samples]
    )
    df.to_csv(proc_dir / "test.csv", index=False)

    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(df["clean_text"].tolist(), df["category"].tolist())
    joblib.dump(pipe, base_dir / "tfidf_logreg_pipeline.joblib")
    return proc_dir, base_dir, dist_dir, final_dir, comp_dir


def test_evaluate_all_skips_incomplete_distilbert_when_weights_missing(tmp_path, capsys):
    proc_dir, base_dir, dist_dir, final_dir, comp_dir = _setup_minimal_eval_fixture(tmp_path)
    # Place config.json without model.safetensors (simulating fresh clone)
    (dist_dir / "config.json").write_text("{}", encoding="utf-8")

    results = evaluate_all(
        processed_dir=proc_dir,
        baseline_dir=base_dir,
        distilbert_dir=dist_dir,
        final_dir=final_dir,
        comparison_dir=comp_dir,
    )
    captured = capsys.readouterr()
    assert "Skipping DistilBERT evaluation" in captured.out
    assert "tfidf_logistic_regression" in results["models"]
    assert "distilbert_fine_tuned" not in results["models"]
    assert results["selected_model"] == "tfidf_logistic_regression"
    assert (final_dir / "tfidf_logreg_pipeline.joblib").exists()
    assert (comp_dir / "model_comparison.json").exists()


def test_evaluate_all_includes_distilbert_when_complete(tmp_path):
    proc_dir, base_dir, dist_dir, final_dir, comp_dir = _setup_minimal_eval_fixture(tmp_path)
    # Build tiny valid DistilBERT artifacts (config.json + model.safetensors) using tracked tokenizer
    tok = AutoTokenizer.from_pretrained(DISTILBERT_DIR, local_files_only=True)
    tok.save_pretrained(dist_dir)
    tiny_cfg = DistilBertConfig(
        vocab_size=tok.vocab_size,
        dim=16,
        n_layers=1,
        n_heads=2,
        hidden_dim=32,
        num_labels=len(CATEGORIES),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    tiny_model = DistilBertForSequenceClassification(tiny_cfg)
    tiny_model.save_pretrained(dist_dir)

    assert (dist_dir / "config.json").exists()
    assert (dist_dir / "model.safetensors").exists()

    results = evaluate_all(
        processed_dir=proc_dir,
        baseline_dir=base_dir,
        distilbert_dir=dist_dir,
        final_dir=final_dir,
        comparison_dir=comp_dir,
    )
    assert "tfidf_logistic_regression" in results["models"]
    assert "distilbert_fine_tuned" in results["models"]
    assert (dist_dir / "metrics.json").exists()
    assert (comp_dir / "model_comparison.png").exists()
