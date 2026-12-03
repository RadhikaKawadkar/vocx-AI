"""
FastAPI Integration Tests for Category Classification Endpoints and Pipeline Compatibility.
Uses an isolated temporary SQLite database so production/local vocx_ai.db is untouched.
"""

import os
import tempfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Point DATABASE_URL to an isolated temporary SQLite DB before importing app.database / app.main
# so FastAPI lifespan startup and seeding never touch backend/vocx_ai.db.
_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="vocx_api_test_"))
_TEST_DB_PATH = _TEST_DB_DIR / "test_category_isolated.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH.as_posix()}"

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models.automation import AutomationRule  # noqa: E402
from app.models.feedback import FeedbackItem  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services.category_service import category_service  # noqa: E402
from app.utils.sample_seeder import seed_database  # noqa: E402
from ml.category_classification.src.config import CATEGORIES  # noqa: E402
from ml.category_classification.src.predictor import CategoryClassifier  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("vocx_test_db") / "test_category.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.mark.parametrize(
    "review, expected",
    [
        ("I was charged twice for my order.", "Payment"),
        ("My package has not arrived yet.", "Delivery"),
        ("I requested a refund but haven't received my money.", "Refund"),
        ("The application keeps crashing whenever I open it.", "Technical"),
        ("I am unable to log into my account.", "Login"),
    ],
)
def test_classify_endpoint_valid_reviews(client: TestClient, review: str, expected: str):
    resp = client.post("/api/v1/category/classify", json={"text": review})
    assert resp.status_code == 200
    data = resp.json()
    assert data["category"] in CATEGORIES
    assert data["primary_category"] == data["category"]
    assert data["category"] == expected
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["secondary_categories"], list)


@pytest.mark.parametrize("bad_text", ["", "   ", "!!!???"])
def test_classify_endpoint_rejects_empty_or_invalid_text(client: TestClient, bad_text: str):
    resp = client.post("/api/v1/category/classify", json={"text": bad_text})
    assert resp.status_code in (400, 422)


def test_classify_endpoint_rejects_missing_or_non_string_payload(client: TestClient):
    resp_missing = client.post("/api/v1/category/classify", json={})
    assert resp_missing.status_code == 422

    resp_int = client.post("/api/v1/category/classify", json={"text": 12345})
    assert resp_int.status_code == 422


def test_ingestion_to_category_and_analytics_pipeline(client: TestClient):
    # 1. English feedback ingestion
    r1 = client.post(
        "/api/v1/feedback/",
        json={
            "original_text": "My package has not arrived yet and tracking is stuck.",
            "source": "PlayStore",
            "location_state": "Maharashtra",
        },
    )
    assert r1.status_code == 201
    fb1 = r1.json()
    assert fb1["category"] == "Delivery"
    assert 0.0 <= fb1["category_confidence"] <= 1.0

    # 2. Hindi regional feedback translated via pipeline before category classification
    r2 = client.post(
        "/api/v1/feedback/",
        json={
            "original_text": "ओटीपी नहीं आ रहा है, लॉगिन करने में बहुत दिक्कत हो रही है। ऐप बार-बार क्रैश हो रहा है।",
            "source": "SupportTicket",
            "location_state": "Delhi",
        },
    )
    assert r2.status_code == 201
    fb2 = r2.json()
    assert fb2["detected_language"] == "hi"
    assert fb2["category"] in CATEGORIES

    # 3. Bulk re-classify endpoint
    bulk_resp = client.post("/api/v1/category/bulk-classify")
    assert bulk_resp.status_code == 200
    assert bulk_resp.json()["classified_records"] >= 2

    # 4. Category analytics endpoint
    analytics_resp = client.get("/api/v1/category/analytics")
    assert analytics_resp.status_code == 200
    analytics_data = analytics_resp.json()
    assert analytics_data["total_records"] >= 2
    assert "distribution" in analytics_data
    assert len(analytics_data["distribution"]) >= 1


def test_existing_routes_unaffected(client: TestClient):
    assert client.get("/health").status_code == 200
    assert client.post("/api/v1/language/detect", json={"text": "My package is late"}).status_code == 200
    assert (
        client.post(
            "/api/v1/translation/translate",
            json={"text": "ओटीपी नहीं आ रहा है", "source_language": "hi"},
        ).status_code
        == 200
    )
    assert client.post("/api/v1/sentiment/predict", json={"text": "Worst delivery ever!"}).status_code == 200
    assert client.post("/api/v1/nlp/analyze", json={"text": "App is crashing"}).status_code == 200
    assert client.get("/api/v1/analytics/dashboard").status_code == 200


def test_seed_database_commits_admin_and_rules_when_model_missing(tmp_path, monkeypatch):
    db_file = tmp_path / "seed_missing_model.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    SessionTest = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    missing_dir = tmp_path / "no_model_here"
    monkeypatch.setattr(category_service, "_classifier", CategoryClassifier(model_dir=missing_dir))

    db = SessionTest()
    try:
        seed_database(db)
        assert db.query(User).filter(User.email == "admin@vocx.ai").count() == 1
        assert db.query(AutomationRule).count() == 2
        assert db.query(FeedbackItem).count() == 0
    finally:
        db.close()
        engine.dispose()


def test_classify_endpoint_returns_503_when_model_missing(client: TestClient, tmp_path, monkeypatch):
    missing_dir = tmp_path / "no_model_here"
    monkeypatch.setattr(category_service, "_classifier", CategoryClassifier(model_dir=missing_dir))
    resp = client.post("/api/v1/category/classify", json={"text": "My package has not arrived yet."})
    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"].lower()
