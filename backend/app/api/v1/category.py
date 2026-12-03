from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.category_service import category_service
from ml.category_classification.src.preprocessing import validate_review_text

router = APIRouter()


class CategoryClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Customer review text to classify")
    sentiment: Optional[str] = "Neutral"

    @field_validator("text")
    @classmethod
    def check_valid_review(cls, value: str) -> str:
        return validate_review_text(value)


class SecondaryCategoryOut(BaseModel):
    category: str
    score: float


class CategoryClassifyResponse(BaseModel):
    category: str
    primary_category: str
    confidence: float
    secondary_categories: List[SecondaryCategoryOut] = []


@router.post("/classify", response_model=CategoryClassifyResponse)
def classify_text(request: CategoryClassifyRequest):
    """Classify customer feedback into one of 5 categories: Payment, Delivery, Refund, Technical, Login."""
    try:
        return category_service.classify_text(request.text, request.sentiment)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Category classification model artifacts unavailable: {exc}",
        ) from exc


@router.post("/bulk-classify")
def bulk_classify_db(db: Session = Depends(get_db)):
    """Bulk classify all feedback records in database using the trained category model."""
    try:
        return category_service.bulk_classify_database(db)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Category classification model artifacts unavailable: {exc}",
        ) from exc


@router.get("/analytics")
def get_category_analytics(db: Session = Depends(get_db)):
    """Get category distribution analytics and issue breakdown."""
    return category_service.get_category_analytics(db)
