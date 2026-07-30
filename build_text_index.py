"""
Build a text-embedding FAISS index over the product catalog, for the QA
sub-task's retrieval step.

Domain: Inventory Management — Smart Inventory Cataloging & Search Assistant
Sub-task: Question Answering 

WHY A LOCAL SENTENCE-TRANSFORMERS MODEL FOR RETRIEVAL, NOT OPENAI EMBEDDINGS:
Embedding ~44k catalog rows via an API means ~44k billed calls just to build
the index once. A small local sentence-transformers model does this for free
and fast, and is a completely reasonable choice for the retrieval half of a
RAG pipeline — the OpenAI/local generation model is still used for the
higher-value step: actually synthesizing a grounded natural-language answer
from the retrieved context (see /qa in app.py).

Usage:
    python build_text_index.py \
        --data-path ./styles.csv \
        --output-dir ./qa-catalog-index

Requires:
    pip install sentence-transformers faiss-cpu pandas tqdm --break-system-packages
"""

import argparse
import json
import os

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def row_to_text(row: pd.Series) -> str:
    """Build a single descriptive text blob per catalog item, combining all
    the structured attributes with the free-text product name — this is what
    gets embedded and searched against for QA retrieval."""
    parts = []
    for col in ["productDisplayName", "gender", "masterCategory", "subCategory",
                "articleType", "baseColour", "season", "usage"]:
        if col in row and pd.notna(row[col]):
            parts.append(str(row[col]))
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Build a text FAISS index over the catalog for QA retrieval")
    parser.add_argument("--data-path", type=str, required=True, help="Path to styles.csv")
    parser.add_argument("--output-dir", type=str, default="./qa-catalog-index")
    parser.add_argument("--model-name", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None,
                         help="Optional cap for a quick smoke test before indexing the full catalog")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.data_path, on_bad_lines="skip")
    if "id" not in df.columns:
        raise ValueError(f"Expected an 'id' column in {args.data_path}. Found: {list(df.columns)}")
    df = df.dropna(subset=["id"]).reset_index(drop=True)

    if args.max_samples is not None and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)
        print(f"Subsampled to {len(df)} rows (--max-samples)")

    print(f"Building text representations for {len(df)} catalog items...")
    texts = [row_to_text(row) for _, row in df.iterrows()]

    print(f"Loading sentence-transformers model '{args.model_name}'...")
    model = SentenceTransformer(args.model_name)
    embedding_dim = model.get_sentence_embedding_dimension()

    print("Computing embeddings...")
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2-normalized so IndexFlatIP == cosine similarity
        convert_to_numpy=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)

    index_path = os.path.join(args.output_dir, "catalog_text.index")
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to {index_path}")

    keep_cols = [c for c in ["id", "productDisplayName", "masterCategory", "subCategory",
                              "articleType", "baseColour", "gender", "season", "usage"] if c in df.columns]
    metadata = df[keep_cols].to_dict(orient="records")
    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)
    print(f"Metadata for {len(metadata)} items saved to {metadata_path}")

    config_path = os.path.join(args.output_dir, "index_config.json")
    with open(config_path, "w") as f:
        json.dump({"model_name": args.model_name, "embedding_dim": embedding_dim}, f)

    print(f"\nDone. Index + metadata saved to: {args.output_dir}")


if __name__ == "__main__":
    main()