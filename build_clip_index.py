"""
Build a CLIP-embedding FAISS index over the product catalog images.

Domain: Inventory Management — Smart Inventory Cataloging & Search Assistant
Sub-task: Visual Similarity Search 

This is a one-time (or periodically re-run) batch job — like the fine-tuning
scripts — not something computed per-request. It walks every image in the
catalog, computes a CLIP image embedding for each, and stores them in a FAISS
index alongside a metadata file (product id, name, category) so the
/visual-search endpoint can look up a new photo against the existing catalog
at request time.

Usage:
    python build_clip_index.py \
        --data-path ./styles.csv \
        --images-dir ./fashion-data/images \
        --output-dir ./clip-catalog-index \
        --batch-size 32

Requires:
    pip install transformers torch faiss-cpu pandas pillow tqdm --break-system-packages

"""

import argparse
import json
import os

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def load_image_safely(path: str):
    try:
        return Image.open(path).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None


def main():
    parser = argparse.ArgumentParser(description="Build a CLIP FAISS index over catalog images")
    parser.add_argument("--data-path", type=str, required=True, help="Path to styles.csv")
    parser.add_argument("--images-dir", type=str, required=True, help="Path to the images/ folder")
    parser.add_argument("--output-dir", type=str, default="./clip-catalog-index")
    parser.add_argument("--model-name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=None,
                         help="Optional cap for a quick smoke test before indexing the full catalog")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"],
                         help="Force a specific device. Use 'cpu' if you hit a segfault on 'mps' "
                              "(a known PyTorch/MPS instability with some vision-model ops on Apple Silicon).")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load catalog metadata ---- #
    df = pd.read_csv(args.data_path, on_bad_lines="skip")
    if "id" not in df.columns:
        raise ValueError(f"Expected an 'id' column in {args.data_path}. Found: {list(df.columns)}")

    keep_cols = [c for c in ["id", "productDisplayName", "masterCategory", "subCategory", "articleType"]
                 if c in df.columns]
    df = df[keep_cols].dropna(subset=["id"])
    df["image_path"] = df["id"].apply(lambda i: os.path.join(args.images_dir, f"{int(i)}.jpg"))
    df = df[df["image_path"].apply(os.path.isfile)].reset_index(drop=True)
    print(f"Found {len(df)} catalog images with valid files.")

    if args.max_samples is not None and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)
        print(f"Subsampled to {len(df)} rows (--max-samples)")

    # ---- Load CLIP ---- #
    print(f"Loading {args.model_name}...")
    processor = CLIPProcessor.from_pretrained(args.model_name)
    model = CLIPModel.from_pretrained(args.model_name).to(device)
    model.eval()

    embedding_dim = model.config.projection_dim  # 512 for clip-vit-base-patch32

    # ---- Compute embeddings in batches ---- #
    all_embeddings = []
    kept_rows = []  # metadata for images that actually loaded successfully

    for start in tqdm(range(0, len(df), args.batch_size), desc="Embedding catalog images"):
        batch_df = df.iloc[start:start + args.batch_size]
        images = []
        rows = []
        for _, row in batch_df.iterrows():
            img = load_image_safely(row["image_path"])
            if img is not None:
                images.append(img)
                rows.append(row)

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
            pooled_output = vision_outputs.pooler_output
            features = model.visual_projection(pooled_output)
            features = features / features.norm(p=2, dim=-1, keepdim=True)  # L2-normalize for cosine similarity

        all_embeddings.append(features.cpu().numpy().astype("float32"))
        kept_rows.extend(rows)

    embeddings = np.vstack(all_embeddings)
    print(f"Computed {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}.")

    # ---- Build FAISS index ---- #
    # IndexFlatIP (inner product) on L2-normalized vectors == cosine similarity search.
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)

    index_path = os.path.join(args.output_dir, "catalog.index")
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to {index_path}")

    # ---- Save metadata, in the SAME order as the FAISS index rows ---- #
    metadata = []
    for row in kept_rows:
        metadata.append({
            "id": int(row["id"]),
            "productDisplayName": row.get("productDisplayName", ""),
            "masterCategory": row.get("masterCategory", ""),
            "subCategory": row.get("subCategory", ""),
            "articleType": row.get("articleType", ""),
            "image_path": row["image_path"],
        })

    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)
    print(f"Metadata for {len(metadata)} items saved to {metadata_path}")

    # ---- Save model config info for the serving endpoint ---- #
    config_path = os.path.join(args.output_dir, "index_config.json")
    with open(config_path, "w") as f:
        json.dump({"model_name": args.model_name, "embedding_dim": embedding_dim}, f)

    print(f"\nDone. Index + metadata saved to: {args.output_dir}")


if __name__ == "__main__":
    main()