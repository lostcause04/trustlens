import os
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import evaluate


ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PROCESSED = os.path.join(ROOT, "data", "processed")
ARTIFACTS = os.path.join(ROOT, "ml", "artifacts")
os.makedirs(ARTIFACTS, exist_ok=True)


def load_data():
    train = pd.read_csv(os.path.join(DATA_PROCESSED, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_PROCESSED, "test.csv"))
    # Label encode
    le = LabelEncoder().fit(train["label"])
    train["y"] = le.transform(train["label"])
    test["y"] = le.transform(test["label"])
    return train, test, le


def to_hf_datasets(train_df: pd.DataFrame, test_df: pd.DataFrame) -> DatasetDict:
    train_ds = Dataset.from_pandas(train_df[["text", "y"]])
    test_ds = Dataset.from_pandas(test_df[["text", "y"]])
    return DatasetDict(train=train_ds, test=test_ds)


def main(model_name: str = "distilroberta-base", epochs: int = 3, batch_size: int = 16):
    train_df, test_df, le = load_data()
    num_labels = len(le.classes_)
    ds = to_hf_datasets(train_df, test_df)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

    ds = ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
            "f1_weighted": f1.compute(predictions=preds, references=labels, average="weighted")["f1"],
        }

    args = TrainingArguments(
        output_dir=os.path.join(ARTIFACTS, "hf_runs"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(os.path.join(ARTIFACTS, "transformer_finetuned"))
    tokenizer.save_pretrained(os.path.join(ARTIFACTS, "transformer_finetuned"))
    # Save label mapping
    with open(os.path.join(ARTIFACTS, "label_classes.txt"), "w", encoding="utf-8") as f:
        for c in le.classes_:
            f.write(f"{c}\n")
    print(f"Saved fine-tuned model and tokenizer to: {os.path.join(ARTIFACTS, 'transformer_finetuned')}")


if __name__ == "__main__":
    main()


