"""
Fine-tune a Vision Transformer (ViT) for inventory product image classification.

Domain: Inventory Management — Smart Inventory Cataloging & Search Assistant
Sub-task: Image Classification 

Dataset: Fashion Product Images Dataset (Kaggle: paramaggarwal/fashion-product-images-dataset)
Expects:
    - styles.csv with columns: id, <label_col> (masterCategory / subCategory / articleType)
    - images/<id>.jpg for each row (the images/ folder from the dataset)

We fine-tune ViT to predict the SAME label column used for the DistilBERT text
classifier, so the two models' predictions can be directly compared (the
"classifier agreement rate" metric in the project design).

Usage:
    python finetune_vit_inventory.py \
        --data-path ./styles.csv \
        --images-dir ./images \
        --label-col subCategory \
        --output-dir ./vit-inventory-classifier \
        --epochs 5

Requires:
    pip install transformers datasets torch torchvision scikit-learn mlflow pandas pillow --break-system-packages
"""

import argparse
import os
import json

import numpy as np
import pandas as pd
import mlflow
import torch
from PIL import Image, UnidentifiedImageError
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
    ViTImageProcessor,
    ViTForImageClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)


# --------------------------------------------------------------------------- #
# Data loading & cleaning
# --------------------------------------------------------------------------- #

def load_and_clean_data(data_path: str, images_dir: str, label_col: str,
                         min_class_count: int = 20) -> pd.DataFrame:
    """Load styles.csv, resolve each row's image path, drop rows whose image
    file is missing or unreadable, and drop rare classes (same rationale as
    the DistilBERT script — stratified splitting needs enough examples per class)."""
    df = pd.read_csv(data_path, on_bad_lines="skip")

    if "id" not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns 'id' and '{label_col}' in {data_path}. Found: {list(df.columns)}"
        )

    df = df[["id", label_col]].dropna()
    df.columns = ["id", "label"]
    df["image_path"] = df["id"].apply(lambda i: os.path.join(images_dir, f"{int(i)}.jpg"))

    exists_mask = df["image_path"].apply(os.path.isfile)
    missing = (~exists_mask).sum()
    if missing:
        print(f"Dropping {missing} rows whose image file is missing under {images_dir}")
    df = df[exists_mask].reset_index(drop=True)

    # Drop classes with too few examples for a stratified split
    counts = df["label"].value_counts()
    keep_labels = counts[counts >= min_class_count].index
    dropped = counts[counts < min_class_count]
    if len(dropped) > 0:
        print(f"Dropping {len(dropped)} rare classes (< {min_class_count} examples): "
              f"{list(dropped.index)}")
    df = df[df["label"].isin(keep_labels)].reset_index(drop=True)

    print(f"Loaded {len(df)} labeled images across {df['label'].nunique()} classes.")
    return df


def load_image_safely(path: str):
    """Some product photos in this dataset are corrupt/truncated — skip them
    rather than letting the whole run crash on one bad file."""
    try:
        return Image.open(path).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None


# --------------------------------------------------------------------------- #
# Dataset preparation
# --------------------------------------------------------------------------- #
#


def build_hf_dataset(df: pd.DataFrame, processor: ViTImageProcessor) -> Dataset:
    def _transform(batch):
        images = [load_image_safely(p) for p in batch["image_path"]]
        valid = [(img, lbl) for img, lbl in zip(images, batch["label"]) if img is not None]
        if not valid:
            # Extremely unlikely (corrupt files are already filtered in
            # load_and_clean_data), but guard against an all-bad batch.
            return {"pixel_values": torch.empty(0, 3, 224, 224), "label": torch.empty(0, dtype=torch.long)}
        imgs, labels = zip(*valid)
        processed = processor(images=list(imgs), return_tensors="pt")
        return {"pixel_values": processed["pixel_values"], "label": torch.tensor(labels, dtype=torch.long)}

    ds = Dataset.from_pandas(df[["image_path", "label_id"]].rename(columns={"label_id": "label"}))
    ds.set_transform(_transform)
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


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Fine-tune ViT for inventory image classification")
    parser.add_argument("--data-path", type=str, required=True, help="Path to styles.csv")
    parser.add_argument("--images-dir", type=str, required=True, help="Path to the images/ folder")
    parser.add_argument("--label-col", type=str, default="subCategory",
                         choices=["masterCategory", "subCategory", "articleType"],
                         help="Should match the --label-col used for the DistilBERT text classifier, "
                              "so predictions from the two models are directly comparable")
    parser.add_argument("--output-dir", type=str, default="./vit-inventory-classifier")
    parser.add_argument("--model-name", type=str, default="google/vit-base-patch16-224")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--min-class-count", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=None,
                         help="If set, randomly subsample to this many rows before splitting — "
                              "useful for a quick smoke test of the full pipeline before committing "
                              "to a run on the full dataset")
    parser.add_argument("--mlflow-experiment", type=str, default="inventory-vit-classification")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- Load & prepare data ---- #
    df = load_and_clean_data(args.data_path, args.images_dir, args.label_col, args.min_class_count)

    if args.max_samples is not None and len(df) > args.max_samples:
        print(f"Subsampling from {len(df)} to {args.max_samples} rows (--max-samples)")
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)

        # Random subsampling can leave a class with too few members for a
        # stratified split even if it cleared the threshold in the full
        # dataset — re-apply the same filter now, on the subsampled data.
        counts = df["label"].value_counts()
        keep_labels = counts[counts >= max(args.min_class_count, 8)].index
        dropped = counts[counts < max(args.min_class_count, 8)]
        if len(dropped) > 0:
            print(f"After subsampling, dropping {len(dropped)} classes that are now too small "
                  f"(< {max(args.min_class_count, 8)} examples): {list(dropped.index)}")
        df = df[df["label"].isin(keep_labels)].reset_index(drop=True)
        print(f"{len(df)} rows remain across {df['label'].nunique()} classes after subsampling.")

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

    processor = ViTImageProcessor.from_pretrained(args.model_name)
    train_ds = build_hf_dataset(train_df, processor)
    val_ds = build_hf_dataset(val_df, processor)
    test_ds = build_hf_dataset(test_df, processor)

    model = ViTForImageClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label={i: name for i, name in enumerate(label_names)},
        label2id={name: i for i, name in enumerate(label_names)},
        ignore_mismatched_sizes=True,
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
        remove_unused_columns=False,
        report_to=[],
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
    with mlflow.start_run(run_name=f"vit-{args.label_col}"):
        mlflow.log_params({
            "model_name": args.model_name,
            "label_col": args.label_col,
            "num_labels": num_labels,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "device": device,
        })

        train_result = trainer.train()
        mlflow.log_metrics({"train_loss": train_result.training_loss})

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
        sns.heatmap(cm, annot=False, cmap="Greens", ax=ax,
                    xticklabels=label_names, yticklabels=label_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — ViT fine-tuned on {args.label_col}")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        os.makedirs(args.output_dir, exist_ok=True)
        cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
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

        # ---- Save model + processor + label names for serving ---- #
        model.save_pretrained(args.output_dir)
        processor.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "label_names.json"), "w") as f:
            json.dump(label_names, f)

        mlflow.log_artifacts(args.output_dir, artifact_path="model")

    print(f"\nDone. Fine-tuned model saved to: {args.output_dir}")
    print("Run `mlflow ui` in this directory to inspect the tracked experiment.")


if __name__ == "__main__":
    main()