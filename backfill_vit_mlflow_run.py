"""
Backfill a proper MLflow run for the ViT image classifier, using the
classification_report.txt and confusion_matrix.png that were saved to disk
independently of MLflow's SQLite tracking store during training on Colab.



Usage:
    python backfill_vit_mlflow_run.py \
        --model-dir ./vit-inventory-classifier \
        --label-col subCategory \
        --mlflow-experiment inventory-vit-classification
"""

import argparse
import os
import re

import mlflow


def parse_classification_report(report_text: str) -> dict:
    """Parse sklearn's classification_report text output into a dict of
    per-class and overall metrics."""
    lines = [l for l in report_text.strip().splitlines() if l.strip()]
    header = lines[0]
    assert "precision" in header and "recall" in header, "Unexpected report format"

    per_class = {}
    overall = {}

    for line in lines[1:]:
        parts = line.rsplit(None, 4)  # split from the right: class name may contain spaces
        if len(parts) != 5:
            # The "accuracy" row is a format outlier — only 3 fields total
            parts2 = line.rsplit(None, 2)
            if len(parts2) == 3 and parts2[0].strip() == "accuracy":
                overall["accuracy"] = float(parts2[1])
            continue

        name, precision, recall, f1, support = parts
        try:
            precision, recall, f1 = float(precision), float(recall), float(f1)
            support = float(support)
        except ValueError:
            continue

        name = name.strip()
        if name in ("macro avg", "weighted avg"):
            key_prefix = "macro" if name == "macro avg" else "weighted"
            overall[f"{key_prefix}_precision"] = precision
            overall[f"{key_prefix}_recall"] = recall
            overall[f"{key_prefix}_f1"] = f1
        else:
            per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": support}

    return {"per_class": per_class, "overall": overall}


def main():
    parser = argparse.ArgumentParser(description="Backfill an MLflow run from a saved classification report")
    parser.add_argument("--model-dir", type=str, required=True,
                         help="Directory containing classification_report.txt and confusion_matrix.png")
    parser.add_argument("--label-col", type=str, default="subCategory")
    parser.add_argument("--model-name", type=str, default="google/vit-base-patch16-224")
    parser.add_argument("--mlflow-experiment", type=str, default="inventory-vit-classification")
    parser.add_argument("--run-name", type=str, default="vit-subCategory-recovered")
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db",
                         help="MLflow tracking URI. Must match whatever your training scripts used, "
                              "or this run will land in a different store than your existing runs.")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    report_path = os.path.join(args.model_dir, "classification_report.txt")
    cm_path = os.path.join(args.model_dir, "confusion_matrix.png")

    if not os.path.isfile(report_path):
        raise FileNotFoundError(f"{report_path} not found — check --model-dir")

    with open(report_path) as f:
        report_text = f.read()

    parsed = parse_classification_report(report_text)
    overall = parsed["overall"]

    print("Parsed overall metrics:")
    for k, v in overall.items():
        print(f"  {k}: {v}")

    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.set_tag("recovered_from", "classification_report.txt (Colab mlflow.db was lost on disconnect)")
        mlflow.log_params({
            "model_name": args.model_name,
            "label_col": args.label_col,
            "num_labels": len(parsed["per_class"]),
        })

        # Log the overall test-set metrics under the same naming convention
        mlflow.log_metrics({
            "test_accuracy": overall.get("accuracy", 0.0),
            "test_f1": overall.get("weighted_f1", 0.0),
            "test_precision": overall.get("weighted_precision", 0.0),
            "test_recall": overall.get("weighted_recall", 0.0),
            "test_macro_f1": overall.get("macro_f1", 0.0),
            "test_macro_precision": overall.get("macro_precision", 0.0),
            "test_macro_recall": overall.get("macro_recall", 0.0),
        })

        # Log per-class F1 too — useful for spotting the weak classes
        # (small-support categories like "Eyes", "Mufflers", "Free Gifts")
        for class_name, metrics in parsed["per_class"].items():
            safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", class_name)
            mlflow.log_metric(f"class_f1_{safe_name}", metrics["f1"])

        mlflow.log_artifact(report_path)
        if os.path.isfile(cm_path):
            mlflow.log_artifact(cm_path)

        label_names_path = os.path.join(args.model_dir, "label_names.json")
        if os.path.isfile(label_names_path):
            mlflow.log_artifact(label_names_path)

    print(f"\nBackfilled run '{args.run_name}' logged under experiment '{args.mlflow_experiment}'.")
    print("Run `mlflow ui` and check — it should now show FINISHED status alongside the two FAILED attempts.")


if __name__ == "__main__":
    main()