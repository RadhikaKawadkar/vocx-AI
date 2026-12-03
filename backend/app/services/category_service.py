import re
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import func, case

from app.models.feedback import FeedbackItem
from app.services.translation_service import translation_service
from app.utils.logger import logger
from ml.category_classification.src.config import CATEGORIES
from ml.category_classification.src.predictor import CategoryClassifier

_PLACEHOLDER_PREFIX_RE = re.compile(r"^\[(?:Translated from [^\]]+|Normalized Hinglish)\]:\s*", re.IGNORECASE)


def resolve_text_for_category(
    original_text: str,
    detected_language: Optional[str] = None,
    english_translation: Optional[str] = None,
) -> str:
    """
    Resolve English text for downstream Category Classification according to the
    VOCX AI pipeline: Language Detection -> Translation -> Category Classification.
    """
    if detected_language == "en":
        return original_text

    if english_translation and not _PLACEHOLDER_PREFIX_RE.match(english_translation.strip()):
        return english_translation

    if detected_language:
        translated, _, _, status_code = translation_service.translate(original_text, detected_language)
        if status_code in ("COMPLETED", "BYPASSED") and not _PLACEHOLDER_PREFIX_RE.match(translated.strip()):
            return translated

    candidate = english_translation or original_text
    stripped = _PLACEHOLDER_PREFIX_RE.sub("", candidate.strip()).strip()
    return stripped or original_text


class CategoryService:
    """
    Backend service wrapping the trained VOCX AI CategoryClassifier.
    Loads saved model artifacts lazily once and reuses them across requests.
    """

    def __init__(self):
        self._classifier = CategoryClassifier()

    def get_classifier(self) -> CategoryClassifier:
        self._classifier.load()
        return self._classifier

    def classify_text(self, text: str, sentiment: Optional[str] = None) -> Dict[str, Any]:
        """
        Classify a customer review into one of the 5 primary categories:
        Payment, Delivery, Refund, Technical, Login.
        """
        result = self._classifier.predict(text)
        return {
            "category": result["category"],
            "primary_category": result["primary_category"],
            "confidence": result["confidence"],
            "secondary_categories": result["secondary_categories"],
        }

    def bulk_classify_database(self, db: Session) -> Dict[str, Any]:
        """Bulk classify all feedback records stored in the database."""
        items = db.query(FeedbackItem).all()
        updated = 0
        skipped = 0

        for item in items:
            text_for_cat = resolve_text_for_category(
                original_text=item.original_text,
                detected_language=item.detected_language,
                english_translation=item.english_translation,
            )
            try:
                res = self.classify_text(text_for_cat, item.sentiment)
                item.category = res["primary_category"]
                item.category_confidence = res["confidence"]
                item.secondary_categories = res["secondary_categories"]
                updated += 1
            except ValueError as exc:
                logger.warning(f"Skipping feedback #{item.id} during bulk classification: {exc}")
                skipped += 1

        db.commit()
        return {
            "classified_records": updated,
            "skipped_records": skipped,
            "status": "completed",
        }

    def get_category_analytics(self, db: Session) -> Dict[str, Any]:
        """Aggregate feedback distribution, confidence, and negative counts per category."""
        total = db.query(FeedbackItem).count()
        if total == 0:
            return {"total_records": 0, "mean_confidence": 0.0, "distribution": []}

        records = (
            db.query(
                func.coalesce(FeedbackItem.category, "Technical"),
                func.count(FeedbackItem.id),
                func.avg(FeedbackItem.category_confidence),
                func.sum(case((FeedbackItem.sentiment == "Negative", 1), else_=0)),
            )
            .group_by(func.coalesce(FeedbackItem.category, "Technical"))
            .all()
        )

        distribution = [
            {
                "category": cat,
                "count": count,
                "percentage": round((count / total) * 100, 1),
                "avg_confidence": round(float(avg_conf or 0.0), 4),
                "negative_count": int(neg_cnt or 0),
            }
            for cat, count, avg_conf, neg_cnt in records
        ]
        distribution.sort(key=lambda x: x["count"], reverse=True)

        mean_conf = db.query(func.avg(FeedbackItem.category_confidence)).scalar() or 0.0
        return {
            "total_records": total,
            "mean_confidence": round(float(mean_conf), 4),
            "distribution": distribution,
        }


category_service = CategoryService()
