import os
import glob
from typing import List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
import pickle

from .utils_text import basic_clean, maybe_lemmatize


DATASETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
FEATURES_DIR = os.path.join(DATA_DIR, "features")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FEATURES_DIR, exist_ok=True)


TEXT_CANDIDATES = [
    "text", "content", "article_text", "review_text", "posting_text",
    "body", "statement", "headline", "title"
]
LABEL_CANDIDATES = ["label", "verdict", "class", "target", "y"]


def load_all_csvs(path: str) -> List[pd.DataFrame]:
    files = glob.glob(os.path.join(path, "*.csv"))
    dataframes: List[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df["__source_file__"] = os.path.basename(f)
            dataframes.append(df)
        except Exception:
            continue
    return dataframes


def pick_columns(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    # Try to assemble text from available columns
    text_col = None
    for c in TEXT_CANDIDATES:
        if c in df.columns:
            text_col = df[c].astype(str)
            break
    if text_col is None:
        # Try concatenate plausible text-bearing columns
        candidates = [c for c in df.columns if c.lower() in TEXT_CANDIDATES]
        if candidates:
            text_col = df[candidates].astype(str).agg(" . ".join, axis=1)
        else:
            # fallback: concatenate all object columns
            obj_cols = df.select_dtypes(include=["object"]).columns
            text_col = df[obj_cols].astype(str).agg(" . ".join, axis=1)

    label_col = None
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            label_col = df[c].astype(str)
            break
    if label_col is None:
        # If no label found, mark as unknown
        label_col = pd.Series(["unknown"] * len(df))
    return text_col, label_col


def normalize_text(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("").map(basic_clean)
    # Optional lemmatization by token
    cleaned = cleaned.map(lambda s: " ".join(maybe_lemmatize(s.split())))
    return cleaned


def main():
    print(f"Loading datasets from: {DATASETS_DIR}")
    dfs = load_all_csvs(DATASETS_DIR)
    if not dfs:
        raise SystemExit(f"No CSV files found in {DATASETS_DIR}")

    unified_rows = []
    for df in dfs:
        text, label = pick_columns(df)
        tmp = pd.DataFrame({"text": text, "label": label, "source": df.get("__source_file__", "unknown")})
        unified_rows.append(tmp)
    data = pd.concat(unified_rows, ignore_index=True)

    # Basic filtering
    data = data.dropna(subset=["text"]).reset_index(drop=True)
    data["text"] = normalize_text(data["text"])
    data = data[data["text"].str.len() > 0].reset_index(drop=True)

    # Train/val split
    train_df, test_df = train_test_split(data, test_size=0.2, random_state=42, stratify=data["label"] if data["label"].nunique() > 1 else None)

    # Save processed CSVs
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Saved processed splits to: {train_path}, {test_path}")

    # TF-IDF features
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2
    )
    X_train = vectorizer.fit_transform(train_df["text"].tolist())
    X_test = vectorizer.transform(test_df["text"].tolist())

    # Persist features and vectorizer
    sparse.save_npz(os.path.join(FEATURES_DIR, "X_train_tfidf.npz"), X_train)
    sparse.save_npz(os.path.join(FEATURES_DIR, "X_test_tfidf.npz"), X_test)
    with open(os.path.join(FEATURES_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    train_df["label"].to_csv(os.path.join(FEATURES_DIR, "y_train.csv"), index=False)
    test_df["label"].to_csv(os.path.join(FEATURES_DIR, "y_test.csv"), index=False)
    print(f"Saved features to: {FEATURES_DIR}")


if __name__ == "__main__":
    main()

import argparse
import os
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump


DEFAULT_TEXT_CANDIDATES = [
    "text",
    "content",
    "article_text",
    "headline",
    "review_text",
    "posting_text",
]
DEFAULT_LABEL_CANDIDATES = [
    "label",
    "verdict",
    "target",
    "y",
]


def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    text_col = next((c for c in DEFAULT_TEXT_CANDIDATES if c in df.columns), None)
    label_col = next((c for c in DEFAULT_LABEL_CANDIDATES if c in df.columns), None)
    if text_col is None:
        raise ValueError(f"Could not find a text column among: {DEFAULT_TEXT_CANDIDATES}")
    if label_col is None:
        raise ValueError(f"Could not find a label column among: {DEFAULT_LABEL_CANDIDATES}")
    return text_col, label_col


def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_and_concat(csv_paths: List[Path]) -> pd.DataFrame:
    frames = []
    for p in csv_paths:
        try:
            df = pd.read_csv(p)
        except Exception:
            try:
                df = pd.read_excel(p)
            except Exception as e:
                raise RuntimeError(f"Failed to read {p}: {e}") from e
        frames.append(df)
    if not frames:
        raise ValueError("No input files found.")
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Preprocess datasets into train/val/test and TF-IDF artifacts.")
    parser.add_argument(
        "--input_glob",
        type=str,
        default=str(Path("datasets") / "*.csv"),
        help="Glob to input CSV/Excel files (supports .csv/.xlsx).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path("data") / "processed"),
        help="Directory to write processed CSV splits.",
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default=str(Path("ml") / "artifacts" / "baselines"),
        help="Directory to write vectorizer and related artifacts.",
    )
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    input_paths = [Path(p) for p in sorted(Path().glob(args.input_glob))]
    if not input_paths:
        # also try xlsx
        input_paths = [Path(p) for p in sorted(Path("datasets").glob("*.xlsx"))]
    df = load_and_concat(input_paths)

    text_col, label_col = detect_columns(df)
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df["text"] = df["text"].map(basic_clean)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.len() > 0]

    # Split train/val/test
    temp_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.random_state, stratify=df["label"]
    )
    train_df, val_df = train_test_split(
        temp_df, test_size=args.val_size / (1 - args.test_size), random_state=args.random_state, stratify=temp_df["label"]
    )

    # Fit TF-IDF on train
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        max_df=0.9,
    )
    vectorizer.fit(train_df["text"].tolist())

    # Write outputs
    output_dir = Path(args.output_dir)
    artifacts_dir = Path(args.artifacts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    dump(vectorizer, artifacts_dir / "tfidf.joblib")
    (artifacts_dir / "labels.txt").write_text("\n".join(sorted(df["label"].astype(str).unique())))

    print(f"Wrote splits to: {output_dir}")
    print(f"Wrote TF-IDF to: {artifacts_dir / 'tfidf.joblib'}")


if __name__ == "__main__":
    main()

import os
import re
import json
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def normalize_label(label: str) -> str:
    if label is None:
        return "Unknown"
    text = str(label).strip().lower()
    mapping = {
        "true": "True",
        "real": "True",
        "genuine": "Genuine",
        "fake": "Fake",
        "false": "Fake",
        "misleading": "Misleading",
        "deceptive": "Deceptive",
        "spam": "Spam",
        "fraudulent": "Fraudulent",
        "suspicious": "Suspicious",
    }
    return mapping.get(text, label if isinstance(label, str) else "Unknown")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_concat_datasets(datasets_dir: str) -> pd.DataFrame:
    frames = []
    for name in os.listdir(datasets_dir):
        path = os.path.join(datasets_dir, name)
        if name.lower().endswith(".csv"):
            df = pd.read_csv(path)
        elif name.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path)
        else:
            continue
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSV/XLSX files found in {datasets_dir}")
    df = pd.concat(frames, ignore_index=True)
    return df


def infer_text_and_label_columns(df: pd.DataFrame) -> Tuple[str, str]:
    candidate_text_cols = ["text", "article", "article_text", "content", "review_text", "posting_text", "headline"]
    candidate_label_cols = ["label", "verdict", "class"]
    text_col = next((c for c in candidate_text_cols if c in df.columns), None)
    label_col = next((c for c in candidate_label_cols if c in df.columns), None)
    if not text_col:
        # fallback to first string-like column
        text_col = df.select_dtypes(include=["object"]).columns[0]
    if not label_col:
        # if no label, create placeholder Unknown
        df["label"] = "Unknown"
        label_col = "label"
    return text_col, label_col


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    datasets_dir = os.path.join(root, "datasets")
    processed_dir = os.path.join(root, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    df = load_concat_datasets(datasets_dir)
    text_col, label_col = infer_text_and_label_columns(df)
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["label"].apply(normalize_label)
    df = df[df["text"].str.len() > 0].dropna(subset=["text", "label"])

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"] if df["label"].nunique() > 1 else None)
    val_df, test_df = train_test_split(test_df, test_size=0.5, random_state=42, stratify=test_df["label"] if test_df["label"].nunique() > 1 else None)

    train_path = os.path.join(processed_dir, "train.csv")
    val_path = os.path.join(processed_dir, "val.csv")
    test_path = os.path.join(processed_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    meta = {
        "num_train": len(train_df),
        "num_val": len(val_df),
        "num_test": len(test_df),
        "labels": sorted(df["label"].unique().tolist()),
    }
    with open(os.path.join(processed_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote processed splits to {processed_dir}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()


