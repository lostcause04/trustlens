import os
from typing import Dict, List, Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np


class TransformerModelService:
    """
    Loads a fine-tuned transformer from ml/artifacts/transformer_finetuned.
    Expects a label_classes.txt file listing labels, one per line.
    """

    def __init__(self, artifacts_dir: Optional[str] = None):
        root = os.path.dirname(os.path.dirname(__file__))
        self.model_dir = artifacts_dir or os.path.join(root, "ml", "artifacts", "transformer_finetuned")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.eval()
        labels_path = os.path.join(os.path.dirname(self.model_dir), "label_classes.txt")
        if not os.path.exists(labels_path):
            labels_path = os.path.join(self.model_dir, "label_classes.txt")
        with open(labels_path, "r", encoding="utf-8") as f:
            self.labels: List[str] = [line.strip() for line in f if line.strip()]

    def get_labels(self) -> List[str]:
        return self.labels

    @torch.no_grad()
    def score_text(self, text: str) -> Dict[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=256)
        outputs = self.model(**inputs)
        logits = outputs.logits.detach().cpu().numpy()[0]
        probs = self._softmax(logits)
        return {label: float(p) for label, p in zip(self.labels, probs)}

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        e = np.exp(x)
        return e / np.sum(e)


