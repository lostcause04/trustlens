import os
import pickle
import numpy as np
from typing import Dict, List, Optional


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


class ClassicalModelService:
    """
    Loads TF-IDF + classical classifier trained via ml/train.py.
    Supports LogisticRegression (predict_proba) and LinearSVC (decision_function).
    """

    def __init__(
        self,
        artifacts_dir: Optional[str] = None,
        prefer: str = "logreg_tfidf.pkl",
    ):
        root = os.path.dirname(os.path.dirname(__file__))
        self.artifacts_dir = artifacts_dir or os.path.join(root, "ml", "artifacts")
        # Load vectorizer
        with open(os.path.join(self.artifacts_dir, "tfidf_vectorizer.pkl"), "rb") as f:
            self.vectorizer = pickle.load(f)
        # Load model, fallback to svm if logreg missing
        model_path = os.path.join(self.artifacts_dir, prefer)
        if not os.path.exists(model_path):
            model_path = os.path.join(self.artifacts_dir, "svm_tfidf.pkl")
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        # Classes
        self.classes_: List[str] = list(getattr(self.model, "classes_", []))

    def get_labels(self) -> List[str]:
        return self.classes_

    def score_text(self, text: str) -> Dict[str, float]:
        X = self.vectorizer.transform([text])
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
        else:
            # decision_function for LinearSVC
            scores = self.model.decision_function(X)
            if scores.ndim == 1:
                # Binary case → convert to prob-like via sigmoid-ish softmax
                scores = np.vstack([-scores, scores]).T
            probs = _softmax(scores[0])
        return {label: float(prob) for label, prob in zip(self.classes_, probs)}


