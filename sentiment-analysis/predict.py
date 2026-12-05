"""
predict.py - Standalone Inference Module for Member 4 (Sentiment Analysis)

Loads the frozen RoBERTa-base 3-class English sentiment checkpoint and exposes
a clean, reusable Python API (`predict_sentiment`, `SentimentPredictor`) plus CLI.

Expected upstream pipeline:
  Regional Feedback -> Member 1 (Language Detection) -> Member 2 (Translation to English)
                    -> Member 3 (Category) -> Member 4 (this module, English input)

Canonical Labels:
  0 -> Negative
  1 -> Neutral
  2 -> Positive
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast

MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = (
    MODULE_ROOT
    / "checkpoints"
    / "roberta"
    / "yelp_english_roberta_base_1epoch_20260928_210911"
    / "model"
)

MAX_LENGTH = 128
CANONICAL_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_DEFAULT_PREDICTOR: Optional["SentimentPredictor"] = None


def normalize_text(text: str) -> str:
    """
    Apply the same conservative text normalization used during training
    (see scripts/preprocess_english.py and docs/preprocessing_spec.md):
      1. Decode HTML entities
      2. Strip residual HTML tags
      3. Replace URLs with [URL]
      4. Unicode NFC normalization
      5. Collapse repeated whitespace and strip ends
    Preserves casing, punctuation, contractions, digits, and emojis.
    """
    text = html.unescape(text)
    text = _HTML_TAG_PATTERN.sub(" ", text)
    text = _URL_PATTERN.sub("[URL]", text)
    text = unicodedata.normalize("NFC", text)
    text = _WHITESPACE_PATTERN.sub(" ", text)
    return text.strip()


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return torch.device(device)
    raise ValueError(f"Unsupported device '{device}'. Use 'auto', 'cpu', or 'cuda'.")


class SentimentPredictor:
    """Reusable wrapper around the frozen RoBERTa-base sentiment checkpoint."""

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        device: str = "auto",
        max_length: int = MAX_LENGTH,
    ) -> None:
        env_dir = os.getenv("VOCX_SENTIMENT_MODEL_DIR")
        resolved_dir = Path(model_dir or env_dir or DEFAULT_MODEL_DIR)

        if not resolved_dir.is_dir():
            raise FileNotFoundError(
                f"Model directory not found: {resolved_dir}. "
                "Ensure the trained RoBERTa checkpoint is present."
            )
        for required_file in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (resolved_dir / required_file).is_file():
                raise FileNotFoundError(
                    f"Missing required model artifact '{required_file}' in {resolved_dir}"
                )

        self.model_dir = resolved_dir
        self.device = _resolve_device(device)
        self.max_length = max_length

        self.tokenizer = RobertaTokenizerFast.from_pretrained(str(self.model_dir))
        self.model = RobertaForSequenceClassification.from_pretrained(
            str(self.model_dir)
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.id2label = {
            int(k): str(v) for k, v in self.model.config.id2label.items()
        } if getattr(self.model.config, "id2label", None) else dict(CANONICAL_LABELS)

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single English customer-feedback string.

        Returns:
            {
                "sentiment": "Negative" | "Neutral" | "Positive",
                "confidence": float,
                "probabilities": {
                    "Negative": float,
                    "Neutral": float,
                    "Positive": float,
                },
            }
        """
        if not isinstance(text, str):
            raise TypeError(
                f"Expected 'text' to be a str, got {type(text).__name__}."
            )

        cleaned = normalize_text(text)
        if not cleaned:
            raise ValueError(
                "Input text is empty or contains only whitespace/HTML tags after normalization."
            )

        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    ).logits
            else:
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits

            probs_tensor = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu()

        probs_list = probs_tensor.tolist()
        pred_idx = int(torch.argmax(probs_tensor).item())
        predicted_label = self.id2label.get(pred_idx, CANONICAL_LABELS[pred_idx])

        probabilities = {
            self.id2label.get(i, CANONICAL_LABELS[i]): round(float(probs_list[i]), 6)
            for i in range(len(CANONICAL_LABELS))
        }
        confidence = round(float(probs_list[pred_idx]), 6)

        return {
            "sentiment": predicted_label,
            "confidence": confidence,
            "probabilities": probabilities,
        }


def load_model(
    model_dir: Optional[Union[str, Path]] = None,
    device: str = "auto",
) -> SentimentPredictor:
    """Load and cache the default SentimentPredictor instance (or create a custom one)."""
    global _DEFAULT_PREDICTOR
    if model_dir is None and device == "auto":
        if _DEFAULT_PREDICTOR is None:
            _DEFAULT_PREDICTOR = SentimentPredictor(device="auto")
        return _DEFAULT_PREDICTOR
    return SentimentPredictor(model_dir=model_dir, device=device)


def predict_sentiment(
    text: str,
    model_dir: Optional[Union[str, Path]] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Convenience callable for downstream integration.
    Uses a cached SentimentPredictor when called with default arguments.
    """
    predictor = load_model(model_dir=model_dir, device=device)
    return predictor.predict(text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standalone RoBERTa sentiment inference on English customer feedback."
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="English customer-feedback text to classify.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional override path to the saved RoBERTa model directory.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: auto).",
    )
    args = parser.parse_args()

    if args.text is None:
        parser.error("Please provide an input text string, e.g. python predict.py \"Great service!\"")

    result = predict_sentiment(args.text, model_dir=args.model_dir, device=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
