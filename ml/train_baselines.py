import argparse
from pathlib import Path
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from joblib import dump, load


def load_splits(processed_dir: Path):
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    return train_df, val_df, test_df


def evaluate(y_true, y_pred, labels):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Train baseline classifiers with TF-IDF features.")
    parser.add_argument("--processed_dir", type=str, default=str(Path("data") / "processed"))
    parser.add_argument("--artifacts_dir", type=str, default=str(Path("ml") / "artifacts" / "baselines"))
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    vectorizer = load(artifacts_dir / "tfidf.joblib")
    train_df, val_df, test_df = load_splits(processed_dir)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["label"])
    y_val = label_encoder.transform(val_df["label"])
    y_test = label_encoder.transform(test_df["label"])

    X_train = vectorizer.transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    candidates = {
        "logreg": LogisticRegression(max_iter=200, n_jobs=None),
        "linear_svc": LinearSVC(),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }

    best_name = None
    best_metrics = None
    best_model = None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        metrics = evaluate(y_val, y_val_pred, label_encoder.classes_)
        print(f"{name}: {metrics}")
        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_name = name
            best_metrics = metrics
            best_model = model

    # Final eval on test
    y_test_pred = best_model.predict(X_test)
    test_metrics = evaluate(y_test, y_test_pred, label_encoder.classes_)
    print(f"Best model: {best_name}")
    print(f"Test metrics: {test_metrics}")

    # Save artifacts
    dump(best_model, artifacts_dir / "model.joblib")
    dump(label_encoder, artifacts_dir / "label_encoder.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps({"val": best_metrics, "test": test_metrics}, indent=2))

    print(f"Saved model to {artifacts_dir / 'model.joblib'}")
    print(f"Saved metrics to {artifacts_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()


