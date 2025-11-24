from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import json
from datetime import datetime, timedelta
import random
import os

# Robust imports whether run as package or script
try:
    from .model_service import ModelService
except ImportError:
    from model_service import ModelService
try:
    from .classical_model_service import ClassicalModelService
except ImportError:
    from classical_model_service import ClassicalModelService
try:
    from .transformer_model_service import TransformerModelService
except ImportError:
    from transformer_model_service import TransformerModelService
try:
    from .explain import lime_top_explanations
except ImportError:
    from explain import lime_top_explanations

app = FastAPI(
    title="TrustLens API",
    description="AI-powered credibility checker for news, reviews, and job postings",
    version="1.0.0"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Mock database (in production, this would be MongoDB)
mock_users = {}
mock_submissions = {}
mock_feedback = {}

# Pydantic Models
class UserCreate(BaseModel):
    email: str
    password: str
    full_name: str

class UserLogin(BaseModel):
    email: str
    password: str

class NewsSubmission(BaseModel):
    headline: str
    article_text: Optional[str] = None
    source_url: Optional[str] = None
    publication_date: Optional[str] = None

class ReviewSubmission(BaseModel):
    review_text: str
    star_rating: int
    reviewer_name: Optional[str] = None
    timestamp: Optional[str] = None

class JobSubmission(BaseModel):
    posting_text: str
    company_name: Optional[str] = None
    job_location: Optional[str] = None
    contact_email: Optional[str] = None
    contact_url: Optional[str] = None

class FeedbackSubmission(BaseModel):
    submission_id: str
    verdict_agreement: bool  # True for agree, False for disagree
    reason: Optional[str] = None

class VerdictResponse(BaseModel):
    submission_id: str
    label: str
    confidence: float
    explanation: List[str]
    timestamp: str

class FeedbackSummary(BaseModel):
    total_feedback: int
    agreed: int
    disagreed: int
    consensus_percentage: float

# Initialize model services
model_service = ModelService()  # zero-shot baseline
classical_service = None
transformer_service = None
try:
    if os.environ.get("TRUSTLENS_MODEL_BACKEND", "").lower() in {"classical", "tfidf"}:
        classical_service = ClassicalModelService()
    if os.environ.get("TRUSTLENS_MODEL_BACKEND", "").lower() in {"transformer", "hf", "bert", "roberta"}:
        transformer_service = TransformerModelService()
except Exception:
    pass

# Authentication (Mock)
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Mock authentication - in production, verify JWT token"""
    return {"user_id": "demo_user", "email": "demo@trustlens.com"}

# API Endpoints
@app.get("/")
async def root():
    return {"message": "TrustLens API is running", "version": "1.0.0"}

@app.post("/auth/register")
async def register(user: UserCreate):
    """Mock user registration"""
    if user.email in mock_users:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    mock_users[user.email] = {
        "email": user.email,
        "full_name": user.full_name,
        "created_at": datetime.now().isoformat()
    }
    
    return {"message": "User registered successfully", "access_token": "mock_jwt_token"}

@app.post("/auth/login")
async def login(user: UserLogin):
    """Mock user login"""
    if user.email not in mock_users:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    return {"message": "Login successful", "access_token": "mock_jwt_token"}

@app.post("/detect/news", response_model=VerdictResponse)
async def detect_news(submission: NewsSubmission, current_user: dict = Depends(get_current_user)):
    """Detect fake news articles"""
    # Prefer classical if labels match expected set
    expected = {"True", "Misleading", "Fake"}
    text = f"{submission.headline}\n\n{submission.article_text or ''}"
    if transformer_service and set(transformer_service.get_labels()) == expected:
        scores = transformer_service.score_text(text)
        label, confidence = model_service.to_label_and_confidence(scores)
        # LIME over transformer backend
        class_names = transformer_service.get_labels()
        def pred_fn(texts):
            return [list(transformer_service.score_text(t).values()) for t in texts]
        explanation = lime_top_explanations(text, class_names, pred_fn, label, top_k=5)
    elif classical_service and set(classical_service.get_labels()) == expected:
        scores = classical_service.score_text(text)
        label, confidence = model_service.to_label_and_confidence(scores)
        # LIME over classical backend
        class_names = classical_service.get_labels()
        def pred_fn(texts):
            return [list(classical_service.score_text(t).values()) for t in texts]
        explanation = lime_top_explanations(text, class_names, pred_fn, label, top_k=5)
    else:
        scores = model_service.score_news(submission.headline, submission.article_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        explanation = [
            "Zero-shot NLI attribution not available; enable classical/transformer for LIME",
        ]
    verdict = VerdictResponse(
        submission_id=f"news_{len(mock_submissions)}",
        label=label,
        confidence=confidence,
        explanation=explanation,
        timestamp=datetime.now().isoformat()
    )
    mock_submissions[verdict.submission_id] = {
        "type": "news",
        "submission": submission.dict(),
        "verdict": verdict.dict(),
        "user_id": current_user["user_id"]
    }
    return verdict

@app.post("/detect/review", response_model=VerdictResponse)
async def detect_review(submission: ReviewSubmission, current_user: dict = Depends(get_current_user)):
    """Detect fake product reviews"""
    expected = {"Genuine", "Deceptive", "Spam"}
    if transformer_service and set(transformer_service.get_labels()) == expected:
        scores = transformer_service.score_text(submission.review_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        class_names = transformer_service.get_labels()
        def pred_fn(texts):
            return [list(transformer_service.score_text(t).values()) for t in texts]
        explanation = lime_top_explanations(submission.review_text, class_names, pred_fn, label, top_k=5)
    elif classical_service and set(classical_service.get_labels()) == expected:
        scores = classical_service.score_text(submission.review_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        class_names = classical_service.get_labels()
        def pred_fn(texts):
            return [list(classical_service.score_text(t).values()) for t in texts]
        explanation = lime_top_explanations(submission.review_text, class_names, pred_fn, label, top_k=5)
    else:
        scores = model_service.score_review(submission.review_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        explanation = [
            "Zero-shot NLI attribution not available; enable classical/transformer for LIME",
        ]
    verdict = VerdictResponse(
        submission_id=f"review_{len(mock_submissions)}",
        label=label,
        confidence=confidence,
        explanation=explanation,
        timestamp=datetime.now().isoformat()
    )
    mock_submissions[verdict.submission_id] = {
        "type": "review",
        "submission": submission.dict(),
        "verdict": verdict.dict(),
        "user_id": current_user["user_id"]
    }
    return verdict

@app.post("/detect/job", response_model=VerdictResponse)
async def detect_job(submission: JobSubmission, current_user: dict = Depends(get_current_user)):
    """Detect fraudulent job postings"""
    expected = {"Real", "Fraudulent", "Suspicious"}
    if transformer_service and set(transformer_service.get_labels()) == expected:
        scores = transformer_service.score_text(submission.posting_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        class_names = transformer_service.get_labels()
        def pred_fn(texts):
            return [list(transformer_service.score_text(t).values()) for t in texts]
        explanation = lime_top_explanations(submission.posting_text, class_names, pred_fn, label, top_k=5)
    elif classical_service and set(classical_service.get_labels()) == expected:
        scores = classical_service.score_text(submission.posting_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        class_names = classical_service.get_labels()
        def pred_fn(texts):
            return [list(classical_service.score_text(t).values()) for t in texts]
        explanation = lime_top_explanations(submission.posting_text, class_names, pred_fn, label, top_k=5)
    else:
        scores = model_service.score_job(submission.posting_text)
        label, confidence = model_service.to_label_and_confidence(scores)
        explanation = [
            "Zero-shot NLI attribution not available; enable classical/transformer for LIME",
        ]
    verdict = VerdictResponse(
        submission_id=f"job_{len(mock_submissions)}",
        label=label,
        confidence=confidence,
        explanation=explanation,
        timestamp=datetime.now().isoformat()
    )
    mock_submissions[verdict.submission_id] = {
        "type": "job",
        "submission": submission.dict(),
        "verdict": verdict.dict(),
        "user_id": current_user["user_id"]
    }
    return verdict

@app.get("/metrics")
async def get_metrics_summary():
    """Return available training/evaluation metrics from ml/artifacts."""
    artifacts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ml", "artifacts")
    summaries: Dict[str, Any] = {}
    try:
        for name in os.listdir(artifacts_dir):
            if name.endswith("_metrics.json"):
                path = os.path.join(artifacts_dir, name)
                with open(path, "r", encoding="utf-8") as f:
                    summaries[name] = json.load(f)
    except Exception:
        pass
    return {"metrics": summaries}

@app.post("/feedback")
async def submit_feedback(feedback: FeedbackSubmission, current_user: dict = Depends(get_current_user)):
    """Submit feedback on AI verdict"""
    if feedback.submission_id not in mock_submissions:
        raise HTTPException(status_code=404, detail="Submission not found")
    
    feedback_id = f"feedback_{len(mock_feedback)}"
    mock_feedback[feedback_id] = {
        "submission_id": feedback.submission_id,
        "user_id": current_user["user_id"],
        "verdict_agreement": feedback.verdict_agreement,
        "reason": feedback.reason,
        "timestamp": datetime.now().isoformat()
    }
    
    return {"message": "Feedback submitted successfully", "feedback_id": feedback_id}

@app.get("/feedback/{submission_id}", response_model=FeedbackSummary)
async def get_feedback_summary(submission_id: str):
    """Get community feedback summary for a submission"""
    if submission_id not in mock_submissions:
        raise HTTPException(status_code=404, detail="Submission not found")
    
    # Count feedback for this submission
    agreed = sum(1 for f in mock_feedback.values() if f["submission_id"] == submission_id and f["verdict_agreement"])
    disagreed = sum(1 for f in mock_feedback.values() if f["submission_id"] == submission_id and not f["verdict_agreement"])
    total = agreed + disagreed
    
    consensus_percentage = (agreed / total * 100) if total > 0 else 0
    
    return FeedbackSummary(
        total_feedback=total,
        agreed=agreed,
        disagreed=disagreed,
        consensus_percentage=consensus_percentage
    )

@app.get("/submissions")
async def get_user_submissions(current_user: dict = Depends(get_current_user)):
    """Get user's submission history"""
    user_submissions = [
        submission for submission in mock_submissions.values()
        if submission["user_id"] == current_user["user_id"]
    ]
    return {"submissions": user_submissions}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
