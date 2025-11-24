from typing import List, Dict, Optional
from functools import lru_cache
import os
from transformers import pipeline
import joblib
from pathlib import Path


class ModelService:
    """
    Real-time credibility scoring using zero-shot NLI.
    This provides immediate utility without offline training.
    """

    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        # Try to load classical ML artifacts if available
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        # Legacy path
        legacy_dir = os.path.join(root, "ml", "artifacts")
        legacy_model_path = os.path.join(legacy_dir, "tfidf_logreg.joblib")
        legacy_le_path = os.path.join(legacy_dir, "label_encoder.joblib")
        # Baselines path (current)
        base_dir = os.path.join(root, "ml", "artifacts", "baselines")
        base_vec_path = os.path.join(base_dir, "tfidf.joblib")
        base_model_path = os.path.join(base_dir, "model.joblib")
        base_le_path = os.path.join(base_dir, "label_encoder.joblib")

        self.pipeline_model = None  # legacy pipeline (tfidf+clf)
        self.vectorizer = None      # separate vectorizer (baselines)
        self.classifier_model = None
        self.label_encoder = None

        try:
            if os.path.exists(legacy_model_path) and os.path.exists(legacy_le_path):
                self.pipeline_model = joblib.load(legacy_model_path)
                self.label_encoder = joblib.load(legacy_le_path)
            elif os.path.exists(base_vec_path) and os.path.exists(base_model_path) and os.path.exists(base_le_path):
                self.vectorizer = joblib.load(base_vec_path)
                self.classifier_model = joblib.load(base_model_path)
                self.label_encoder = joblib.load(base_le_path)
        except Exception:
            self.pipeline_model = None
            self.vectorizer = None
            self.classifier_model = None
            self.label_encoder = None

        # Fallback zero-shot pipeline (used when no local model artifacts)
        self.classifier = None
        if self.pipeline_model is None and self.classifier_model is None:
            self.classifier = pipeline("zero-shot-classification", model=model_name)

    @staticmethod
    def _format_text(text: str, headline: Optional[str] = None) -> str:
        if headline:
            return f"{headline}\n\n{text or ''}"
        return text or ""

    @lru_cache(maxsize=32)
    def _candidate_labels_news(self) -> List[str]:
        return ["True", "Misleading", "Fake"]

    @lru_cache(maxsize=32)
    def _candidate_labels_review(self) -> List[str]:
        return ["Genuine", "Deceptive", "Spam"]

    @lru_cache(maxsize=32)
    def _candidate_labels_job(self) -> List[str]:
        return ["Real", "Fraudulent", "Suspicious"]

    def _classify(self, text: str, labels: List[str]) -> Dict[str, float]:
        # If we have a local TF-IDF pipeline or vectorizer+model and its label set fits the task, use it
        if self.label_encoder is not None:
            classes = self.label_encoder.classes_.tolist()
            try:
                if self.pipeline_model is not None:
                    # Legacy pipeline contains vectorizer internally
                    if hasattr(self.pipeline_model, "predict_proba"):
                        proba = self.pipeline_model.predict_proba([text])[0]
                        scores_all = {classes[i]: float(proba[i]) for i in range(len(classes))}
                    else:
                        pred = int(self.pipeline_model.predict([text])[0])
                        scores_all = {classes[pred]: 1.0}
                elif self.vectorizer is not None and self.classifier_model is not None:
                    X = self.vectorizer.transform([text])
                    if hasattr(self.classifier_model, "predict_proba"):
                        proba = self.classifier_model.predict_proba(X)[0]
                        scores_all = {classes[i]: float(proba[i]) for i in range(len(classes))}
                    else:
                        pred = int(self.classifier_model.predict(X)[0])
                        scores_all = {classes[pred]: 1.0}
                else:
                    scores_all = {}

                if scores_all:
                    subset_scores = {l: scores_all.get(l, 0.0) for l in labels}
                    total = sum(subset_scores.values()) or 1.0
                    normalized = {l: v / total for l, v in subset_scores.items()}
                    return normalized
            except Exception:
                # Fall through to zero-shot
                pass

        # Otherwise use zero-shot
        result = self.classifier(text, candidate_labels=labels, multi_label=False)
        scores = {label: score for label, score in zip(result["labels"], result["scores"])}
        return scores

    def score_news(self, headline: str, article_text: Optional[str]) -> Dict[str, float]:
        text = self._format_text(article_text, headline=headline)
        return self._classify(text, self._candidate_labels_news())

    def score_review(self, review_text: str) -> Dict[str, float]:
        return self._classify(review_text, self._candidate_labels_review())

    def score_job(self, posting_text: str) -> Dict[str, float]:
        return self._classify(posting_text, self._candidate_labels_job())

    @staticmethod
    def to_label_and_confidence(scores: Dict[str, float]) -> (str, float):
        best_label = max(scores, key=scores.get)
        return best_label, float(scores[best_label])


