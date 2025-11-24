import os
import json
import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report


ROOT = os.path.dirname(os.path.dirname(__file__))
FEATURES_DIR = os.path.join(ROOT, "data", "features")
ARTIFACTS_DIR = os.path.join(ROOT, "ml", "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def load_features():
    X_train = sparse.load_npz(os.path.join(FEATURES_DIR, "X_train_tfidf.npz"))
    X_test = sparse.load_npz(os.path.join(FEATURES_DIR, "X_test_tfidf.npz"))
    y_train = pd.read_csv(os.path.join(FEATURES_DIR, "y_train.csv"))["label"].astype(str).values
    y_test = pd.read_csv(os.path.join(FEATURES_DIR, "y_test.csv"))["label"].astype(str).values
    with open(os.path.join(FEATURES_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return X_train, X_test, y_train, y_test, vectorizer


def evaluate_and_save(model, name, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_test, y_pred, zero_division=0)
    metrics = {
        "accuracy": float(acc),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "classification_report": report,
    }
    with open(os.path.join(ARTIFACTS_DIR, f"{name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{name}] accuracy={acc:.4f} f1_w={f1:.4f}")
    return metrics


def main():
    X_train, X_test, y_train, y_test, vectorizer = load_features()

    # Logistic Regression
    logreg = LogisticRegression(max_iter=2000, n_jobs=-1)
    logreg.fit(X_train, y_train)
    with open(os.path.join(ARTIFACTS_DIR, "logreg_tfidf.pkl"), "wb") as f:
        pickle.dump(logreg, f)
    evaluate_and_save(logreg, "logreg_tfidf", X_test, y_test)

    # Linear SVM
    svm = LinearSVC()
    svm.fit(X_train, y_train)
    with open(os.path.join(ARTIFACTS_DIR, "svm_tfidf.pkl"), "wb") as f:
        pickle.dump(svm, f)
    evaluate_and_save(svm, "svm_tfidf", X_test, y_test)

    # Save vectorizer copy to artifacts for deployment pairing
    with open(os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Artifacts saved to: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

import os
import json
from typing import Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import joblib


def load_splits(processed_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    val = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    test = pd.read_csv(os.path.join(processed_dir, "test.csv"))
    return train, val, test


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(root, "data", "processed")
    artifacts_dir = os.path.join(root, "ml", "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    train_df, val_df, test_df = load_splits(processed_dir)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["label"])
    y_val = label_encoder.transform(val_df["label"])
    y_test = label_encoder.transform(test_df["label"])

    clf = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
            ("lr", LogisticRegression(max_iter=200, n_jobs=4)),
        ]
    )
    clf.fit(train_df["text"], y_train)

    # Evaluate on validation and test
    def report_split(name: str, texts, y_true):
        y_pred = clf.predict(texts)
        report = classification_report(y_true, y_pred, target_names=label_encoder.classes_, output_dict=True, zero_division=0)
        print(f"{name} classification report:")
        print(json.dumps(report, indent=2))
        return report

    val_report = report_split("Validation", val_df["text"], y_val)
    test_report = report_split("Test", test_df["text"], y_test)

    # Persist artifacts
    joblib.dump(clf, os.path.join(artifacts_dir, "tfidf_logreg.joblib"))
    joblib.dump(label_encoder, os.path.join(artifacts_dir, "label_encoder.joblib"))
    with open(os.path.join(artifacts_dir, "metrics.json"), "w") as f:
        json.dump({"val": val_report, "test": test_report}, f, indent=2)

    print(f"Saved artifacts to {artifacts_dir}")


if __name__ == "__main__":
    main()


