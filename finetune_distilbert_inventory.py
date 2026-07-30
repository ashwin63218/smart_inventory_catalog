"""
Fine-tune DistilBERT for inventory product category classification.

Domain: Inventory Management — Smart Inventory Cataloging & Search Assistant
Sub-task: Text Classification 

Dataset: Fashion Product Images Dataset (Kaggle: paramaggarwal/fashion-product-images-dataset)
Expects a `styles.csv` with at least these columns:
    id, productDisplayName, masterCategory, subCategory, articleType,
    baseColour, gender, season, year, usage

We fine-tune DistilBERT to predict `masterCategory` (or `subCategory` — see
--label-col) from the free-text `productDisplayName` field. This is the
sub-task that feeds the catalog auto-tagging step of the pipeline.

Usage:
    python finetune_distilbert_inventory.py \
    --data-path ./styles.csv \
    --label-col subCategory \
    --output-dir ./distilbert-inventory-classifier \
    --epochs 4
Requires:
    pip install transformers datasets torch scikit-learn mlflow pandas --break-system-packages
"""

import argparse
import os
import json

import numpy as np
import pandas as pd
import mlflow
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    pipeline,
)


# --------------------------------------------------------------------------- #
# Data loading & cleaning
# --------------------------------------------------------------------------- #

def load_and_clean_data(data_path: str, label_col: str, min_class_count: int = 20) -> pd.DataFrame:
    """Load styles.csv, drop rows with missing text/label, and drop rare classes
    (classes with too few examples can't be safely stratified into train/val/test)."""
    df = pd.read_csv(data_path, on_bad_lines="skip")

    if "productDisplayName" not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns 'productDisplayName' and '{label_col}' in {data_path}. "
            f"Found: {list(df.columns)}"
        )

    df = df[["productDisplayName", label_col]].dropna()
    df.columns = ["text", "label"]
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]

    # Drop classes with too few examples for a stratified split
    counts = df["label"].value_counts()
    keep_labels = counts[counts >= min_class_count].index
    dropped = counts[counts < min_class_count]
    if len(dropped) > 0:
        print(f"Dropping {len(dropped)} rare classes (< {min_class_count} examples): "
              f"{list(dropped.index)}")
    df = df[df["label"].isin(keep_labels)].reset_index(drop=True)

    print(f"Loaded {len(df)} labeled examples across {df['label'].nunique()} classes.")
    return df


# --------------------------------------------------------------------------- #
# Tokenization
# --------------------------------------------------------------------------- #

def tokenize_dataset(df: pd.DataFrame, tokenizer, max_length: int = 64) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "label"}))

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)

    ds = ds.map(_tokenize, batched=True)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return ds


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def zero_shot_baseline_accuracy(test_df: pd.DataFrame, label_names: list, sample_size: int = 200) -> float:
    """Baseline for comparison: a base (not fine-tuned) DistilBERT-based zero-shot
    classifier over the same label set, evaluated on a sample of the test set.
    This gives the 'before fine-tuning' number to report alongside the fine-tuned result."""
    sample = test_df.sample(min(sample_size, len(test_df)), random_state=42)
    clf = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
    correct = 0
    for _, row in sample.iterrows():
        result = clf(row["text"], candidate_labels=label_names, multi_label=False)
        pred = result["labels"][0]
        if pred == row["label"]:
            correct += 1
    return correct / len(sample)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for inventory category classification")
    parser.add_argument("--data-path", type=str, required=True, help="Path to styles.csv")
    parser.add_argument("--label-col", type=str, default="subCategory",
                         choices=["masterCategory", "subCategory", "articleType"],
                         help="Which column to use as the classification target")
    parser.add_argument("--output-dir", type=str, default="./distilbert-inventory-classifier")
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--min-class-count", type=int, default=20)
    parser.add_argument("--run-baseline", action="store_true",
                         help="Also compute a zero-shot base-model baseline accuracy for comparison")
    parser.add_argument("--mlflow-experiment", type=str, default="inventory-distilbert-classification")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- Load & prepare data ---- #
    df = load_and_clean_data(args.data_path, args.label_col, args.min_class_count)

    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df["label"])
    label_names = list(label_encoder.classes_)
    num_labels = len(label_names)

    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df["label_id"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label_id"], random_state=42
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_name)
    train_ds = tokenize_dataset(train_df, tokenizer, args.max_length)
    val_ds = tokenize_dataset(val_df, tokenizer, args.max_length)
    test_ds = tokenize_dataset(test_df, tokenizer, args.max_length)

    model = DistilBertForSequenceClassification.from_pretrained(
        args.model_name, num_labels=num_labels
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],  # we log to MLflow manually for full control
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # ---- MLflow-tracked training run ---- #
    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=f"distilbert-{args.label_col}"):
        mlflow.log_params({
            "model_name": args.model_name,
            "label_col": args.label_col,
            "num_labels": num_labels,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "device": device,
        })

        train_result = trainer.train()
        mlflow.log_metrics({
            "train_loss": train_result.training_loss,
        })

        # Log per-epoch eval metrics from the trainer's log history
        for entry in trainer.state.log_history:
            if "eval_f1" in entry:
                step = entry.get("epoch", 0)
                mlflow.log_metrics({
                    "eval_accuracy": entry.get("eval_accuracy", 0),
                    "eval_f1": entry.get("eval_f1", 0),
                    "eval_precision": entry.get("eval_precision", 0),
                    "eval_recall": entry.get("eval_recall", 0),
                    "eval_loss": entry.get("eval_loss", 0),
                }, step=int(step * 100))

        # ---- Final evaluation on held-out test set ---- #
        test_metrics = trainer.evaluate(test_ds)
        test_metrics = {f"test_{k.replace('eval_', '')}": v for k, v in test_metrics.items()}
        mlflow.log_metrics(test_metrics)
        print("Test set metrics:", json.dumps(test_metrics, indent=2))

        # ---- Confusion matrix artifact ---- #
        preds = trainer.predict(test_ds)
        y_pred = np.argmax(preds.predictions, axis=-1)
        y_true = preds.label_ids

        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(max(8, num_labels * 0.4), max(6, num_labels * 0.4)))
        sns.heatmap(cm, annot=False, cmap="Blues", ax=ax,
                    xticklabels=label_names, yticklabels=label_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — DistilBERT fine-tuned on {args.label_col}")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
        os.makedirs(args.output_dir, exist_ok=True)
        plt.savefig(cm_path, dpi=150)
        plt.close()
        mlflow.log_artifact(cm_path)

        # ---- Classification report artifact ---- #
        report = classification_report(y_true, y_pred, target_names=label_names, zero_division=0)
        report_path = os.path.join(args.output_dir, "classification_report.txt")
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path)
        print(report)

        # ---- Optional: base-model zero-shot baseline for before/after comparison ---- #
        if args.run_baseline:
            print("Computing zero-shot baseline accuracy on a test sample (this can take a while)...")
            baseline_acc = zero_shot_baseline_accuracy(test_df, label_names)
            mlflow.log_metric("baseline_zero_shot_accuracy", baseline_acc)
            print(f"Baseline (zero-shot, base model) accuracy: {baseline_acc:.4f}")
            print(f"Fine-tuned accuracy:                        {test_metrics['test_accuracy']:.4f}")

        # ---- Save model + tokenizer + label encoder for serving ---- #
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "label_names.json"), "w") as f:
            json.dump(label_names, f)

        mlflow.log_artifacts(args.output_dir, artifact_path="model")

    print(f"\nDone. Fine-tuned model saved to: {args.output_dir}")
    print("Run `mlflow ui` in this directory to inspect the tracked experiment.")


if __name__ == "__main__":
    main()