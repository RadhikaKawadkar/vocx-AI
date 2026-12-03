"""
Reproducible Text Preprocessing Pipeline for VOCX AI Category Classification.

Design Principles:
- Preserve negation words ("not", "never", "unable", "no", "don't", "haven't", "can't", "won't")
  because negation carries critical signal in customer complaints (e.g. "not arrived", "unable to log in").
- Preserve meaningful punctuation semantics lightly while cleaning URLs, HTML tags,
  control characters, and erratic whitespace.
- Consistent between training, evaluation, and live API inference.
"""

import re
from typing import List


_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_TEMPLATE_VAR_PATTERN = re.compile(r"\{\{[^}]+\}\}")
_WHITESPACE_PATTERN = re.compile(r"\s+")
# Keep letters, digits, basic sentence punctuation, apostrophes, and hyphens
_ALLOWED_CHARS_PATTERN = re.compile(r"[^a-zA-Z0-9\s\.\,\!\?\'\-\/\:]")

# Negation / key contraction expansion map to preserve negation signal uniformly
_CONTRACTION_MAP = {
    r"\bcan't\b": "cannot",
    r"\bcant\b": "cannot",
    r"\bwon't\b": "will not",
    r"\bwont\b": "will not",
    r"\bdon't\b": "do not",
    r"\bdont\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdoesnt\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bdidnt\b": "did not",
    r"\bhaven't\b": "have not",
    r"\bhavent\b": "have not",
    r"\bhasn't\b": "has not",
    r"\bhasnt\b": "has not",
    r"\bisn't\b": "is not",
    r"\bisnt\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bcouldn't\b": "could not",
    r"\bwouldn't\b": "would not",
    r"\bshouldn't\b": "should not",
    r"\bi'm\b": "i am",
    r"\bi've\b": "i have",
    r"\bi'd\b": "i would",
    r"\bi'll\b": "i will",
    r"\bit's\b": "it is",
}
_COMPILED_CONTRACTIONS = [
    (re.compile(pattern, re.IGNORECASE), repl)
    for pattern, repl in _CONTRACTION_MAP.items()
]


def validate_review_text(text: object) -> str:
    """Validate that input is a non-empty string with meaningful alphanumeric content."""
    if not isinstance(text, str):
        raise ValueError("Review text must be a string.")
    stripped = text.strip()
    if not stripped:
        raise ValueError("Review text cannot be empty or whitespace-only.")
    if not re.search(r"[a-zA-Z0-9]", stripped):
        raise ValueError("Review text must contain alphanumeric characters.")
    return stripped


def preprocess_text(text: str, lowercase: bool = True) -> str:
    """
    Clean and normalize a single customer review while preserving negations
    and domain-relevant tokens.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if not cleaned:
        return ""

    # Remove HTML tags, URLs, emails, and template placeholders
    cleaned = _HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _EMAIL_PATTERN.sub(" ", cleaned)
    cleaned = _TEMPLATE_VAR_PATTERN.sub(" ", cleaned)

    # Normalize curly apostrophes/quotes
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')

    if lowercase:
        cleaned = cleaned.lower()

    # Expand key contractions (preserves "not" explicitly for both TF-IDF and transformers)
    for pattern, repl in _COMPILED_CONTRACTIONS:
        cleaned = pattern.sub(repl, cleaned)

    # Remove non-standard special characters while retaining basic punctuation
    cleaned = _ALLOWED_CHARS_PATTERN.sub(" ", cleaned)

    # Collapse repeated punctuation (e.g., "!!!" -> "!")
    cleaned = re.sub(r"([!?.,])\1+", r"\1", cleaned)

    # Normalize whitespace
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def preprocess_batch(texts: List[str], lowercase: bool = True) -> List[str]:
    """Preprocess a list of customer review strings."""
    return [preprocess_text(t, lowercase=lowercase) for t in texts]


def simple_tokenize(text: str) -> List[str]:
    """Lightweight whitespace/punctuation tokenizer for EDA and TF-IDF inspection."""
    norm = preprocess_text(text, lowercase=True)
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", norm)
