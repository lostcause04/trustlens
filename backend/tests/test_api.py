import pytest
from fastapi.testclient import TestClient

# Import the FastAPI app
from backend.main import app
import backend.main as main_module
import os


class FakeModelService:
    def score_news(self, headline, article_text):
        return {"True": 0.9, "Misleading": 0.05, "Fake": 0.05}

    def score_review(self, review_text):
        return {"Genuine": 0.85, "Deceptive": 0.1, "Spam": 0.05}

    def score_job(self, posting_text):
        return {"Real": 0.8, "Suspicious": 0.15, "Fraudulent": 0.05}

    @staticmethod
    def to_label_and_confidence(scores):
        label = max(scores, key=scores.get)
        return label, float(scores[label])


@pytest.fixture(autouse=True)
def mock_model_service(monkeypatch):
    # Monkeypatch the global model_service in main to avoid downloading transformers models
    monkeypatch.setattr(main_module, "model_service", FakeModelService())
    yield


@pytest.fixture
def client():
    return TestClient(app)


def auth_header():
    return {"Authorization": "Bearer mock_jwt_token"}


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["message"] == "TrustLens API is running"


def test_register_and_login_flow(client):
    # Register
    r = client.post(
        "/auth/register",
        json={"email": "test@example.com", "password": "pass123", "full_name": "Test User"},
    )
    assert r.status_code == 200
    assert "access_token" in r.json()

    # Login
    r = client.post(
        "/auth/login",
        json={"email": "test@example.com", "password": "pass123"},
    )
    assert r.status_code == 200
    assert "access_token" in r.json()


def test_detect_news(client):
    r = client.post(
        "/detect/news",
        headers=auth_header(),
        json={"headline": "Sample Headline", "article_text": "Some article text."},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["label"] in ["True", "Misleading", "Fake"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["explanation"], list)


def test_detect_review(client):
    r = client.post(
        "/detect/review",
        headers=auth_header(),
        json={"review_text": "Great product!", "star_rating": 5},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["label"] in ["Genuine", "Deceptive", "Spam"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["explanation"], list)


def test_detect_job_and_feedback_flow(client):
    # Detect job
    r = client.post(
        "/detect/job",
        headers=auth_header(),
        json={"posting_text": "Job posting content", "company_name": "Acme Inc."},
    )
    assert r.status_code == 200
    verdict = r.json()
    submission_id = verdict["submission_id"]
    assert submission_id.startswith("job_")

    # Submit feedback
    r = client.post(
        "/feedback",
        headers=auth_header(),
        json={"submission_id": submission_id, "verdict_agreement": True, "reason": "Looks legit"},
    )
    assert r.status_code == 200
    feedback_id = r.json()["feedback_id"]
    assert feedback_id.startswith("feedback_")

    # Get feedback summary
    r = client.get(f"/feedback/{submission_id}")
    assert r.status_code == 200
    summary = r.json()
    assert summary["total_feedback"] >= 1
    assert summary["agreed"] >= 1
    assert 0.0 <= summary["consensus_percentage"] <= 100.0


def test_get_submissions(client):
    # Create a submission to ensure history not empty
    client.post(
        "/detect/news",
        headers=auth_header(),
        json={"headline": "Another Headline", "article_text": "Body"},
    )
    r = client.get("/submissions", headers=auth_header())
    assert r.status_code == 200
    data = r.json()
    assert "submissions" in data
    assert isinstance(data["submissions"], list)


def test_metrics_endpoint(client, tmp_path, monkeypatch):
    # Create a fake metrics file in ml/artifacts
    artifacts_dir = tmp_path / "ml" / "artifacts"
    artifacts_dir.mkdir(parents=True)
    metrics_path = artifacts_dir / "logreg_tfidf_metrics.json"
    metrics_path.write_text('{"accuracy": 0.9, "f1_weighted": 0.88}', encoding="utf-8")

    # Monkeypatch path resolution to point to our temp artifacts dir
    def fake_listdir(_):
        return ["logreg_tfidf_metrics.json"]

    def fake_open(path, mode="r", encoding=None):
        return open(metrics_path, mode, encoding=encoding)  # noqa: P201

    monkeypatch.setattr(os, "listdir", fake_listdir)

    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "metrics" in data
    assert "logreg_tfidf_metrics.json" in data["metrics"]

