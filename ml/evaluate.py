import argparse
from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from joblib import load


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved baseline model.")
    parser.add_argument("--processed_dir", type=str, default=str(Path("data") / "processed"))
    parser.add_argument("--artifacts_dir", type=str, default=str(Path("ml") / "artifacts" / "baselines"))
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    artifacts_dir = Path(args.artifacts_dir)

    vectorizer = load(artifacts_dir / "tfidf.joblib")
    model = load(artifacts_dir / "model.joblib")
    label_encoder = load(artifacts_dir / "label_encoder.joblib")

    test_df = pd.read_csv(processed_dir / "test.csv")
    X_test = vectorizer.transform(test_df["text"])
    y_true = label_encoder.transform(test_df["label"])
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    report = {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1, "confusion_matrix": cm}
    (artifacts_dir / "test_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

import os
import json
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import LabelBinarizer


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(root, "data", "processed")
    artifacts_dir = os.path.join(root, "ml", "artifacts")

    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    clf = joblib.load(os.path.join(artifacts_dir, "tfidf_logreg.joblib"))
    label_encoder = joblib.load(os.path.join(artifacts_dir, "label_encoder.joblib"))

    y_true = label_encoder.transform(test_df["label"])
    y_pred = clf.predict(test_df["text"])
    y_proba = clf.predict_proba(test_df["text"])

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    # AUC (one-vs-rest)
    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)
    try:
        auc = roc_auc_score(y_true_bin, y_proba, average="weighted", multi_class="ovr")
    except Exception:
        auc = None

    metrics = {
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "auc_weighted_ovr": auc,
        "num_test": len(test_df),
        "labels": label_encoder.classes_.tolist(),
    }
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(artifacts_dir, "metrics_simple.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()


