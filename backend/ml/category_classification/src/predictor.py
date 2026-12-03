"""
Production Inference Wrapper for VOCX AI Category Classification.

Loads the saved final model artifacts (either Fine-Tuned DistilBERT or
TF-IDF + Logistic Regression) once at initialization / first request and
provides clean prediction methods without retraining.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import CATEGORIES, FINAL_MODEL_DIR
from .preprocessing import preprocess_text, validate_review_text


class CategoryClassifier:
    """Thread-safe lazy-loading inference wrapper for the saved category model."""

    def __init__(self, model_dir: Optional[Path] = None):
        env_dir = os.getenv("CATEGORY_MODEL_DIR")
        self.model_dir = Path(model_dir or env_dir or FINAL_MODEL_DIR)
        self._loaded = False
        self.model_type: str = ""
        self.categories: List[str] = list(CATEGORIES)
        self._baseline_pipe = None
        self._tokenizer = None
        self._transformer = None
        self._device = torch.device("cpu")

    def load(self) -> None:
        """Load saved model artifacts from disk without retraining."""
        if self._loaded:
            return

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Saved category model directory not found: {self.model_dir}")

        meta_path = self.model_dir / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.model_type = meta.get("selected_model", "")
            self.categories = meta.get("categories", list(CATEGORIES))

        if (self.model_dir / "config.json").exists() and (
            self.model_type == "distilbert_fine_tuned" or not (self.model_dir / "tfidf_logreg_pipeline.joblib").exists()
        ):
            self.model_type = "distilbert_fine_tuned"
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            self._transformer = AutoModelForSequenceClassification.from_pretrained(
                self.model_dir, local_files_only=True
            )
            self._transformer.to(self._device)
            self._transformer.eval()
        elif (self.model_dir / "tfidf_logreg_pipeline.joblib").exists():
            self.model_type = "tfidf_logistic_regression"
            self._baseline_pipe = joblib.load(self.model_dir / "tfidf_logreg_pipeline.joblib")
        else:
            raise FileNotFoundError(
                f"No valid model artifacts (DistilBERT config.json or tfidf_logreg_pipeline.joblib) in {self.model_dir}"
            )

        self._loaded = True

    def predict(self, text: str) -> Dict[str, Any]:
        """Predict primary category, confidence, and secondary scores for a single review."""
        validated = validate_review_text(text)
        self.load()

        cleaned = preprocess_text(validated, lowercase=True)
        if not cleaned:
            raise ValueError("Review text contains no valid content after normalization.")

        if self.model_type == "distilbert_fine_tuned":
            enc = self._tokenizer(
                cleaned,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                logits = self._transformer(**enc).logits
                probs_tensor = torch.softmax(logits, dim=-1)[0]
            prob_map = {
                self._transformer.config.id2label[idx]: round(float(probs_tensor[idx].item()), 4)
                for idx in range(len(probs_tensor))
            }
        else:
            probs_arr = self._baseline_pipe.predict_proba([cleaned])[0]
            classes = list(self._baseline_pipe.classes_)
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}

        sorted_probs = sorted(prob_map.items(), key=lambda x: x[1], reverse=True)
        primary_category, confidence = sorted_probs[0]
        secondary = [
            {"category": cat, "score": score}
            for cat, score in sorted_probs[1:3]
            if score >= 0.05
        ]

        return {
            "category": primary_category,
            "primary_category": primary_category,
            "confidence": confidence,
            "secondary_categories": secondary,
            "probabilities": prob_map,
            "model_name": self.model_type,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict categories for a batch of reviews."""
        return [self.predict(t) for t in texts]
