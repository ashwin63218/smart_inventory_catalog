"""
Build domain-specific NER patterns for the Smart Inventory Cataloging & Search Assistant.

Domain: Inventory Management — Smart Inventory Cataloging & Search Assistant
Sub-task: Named Entity Recognition 

WHY RULE-BASED INSTEAD OF A GENERIC OFF-THE-SHELF NER MODEL:
Generic NER models (e.g. dslim/bert-base-NER) are trained to detect people,
organizations, locations, and miscellaneous entities — not colors, fabrics,
or fashion brands. Running one on "Blue cotton Nike jacket" would not
reliably tag "blue" as a color or "cotton" as a material, since those aren't
entity types it was trained to recognize. Instead, this script builds a
spaCy EntityRuler with patterns derived directly from the catalog's own
vocabulary, which gives entity types that actually matter for this domain:
COLOR, BRAND, MATERIAL, ARTICLE_TYPE.

Usage:
    python build_ner_patterns.py --data-path ./styles.csv --output-path ./ner_patterns.json

Requires:
    pip install pandas --break-system-packages
"""

import argparse
import json
from collections import Counter

import pandas as pd

# Curated material vocabulary — not present as a column in the dataset, so
# this list is hand-picked to cover common fashion/textile materials likely
# to appear in product descriptions.
MATERIALS = [
    "cotton", "polyester", "leather", "wool", "denim", "silk", "nylon",
    "rayon", "linen", "suede", "canvas", "velvet", "fleece", "cashmere",
    "spandex", "lycra", "corduroy", "chiffon", "satin", "mesh",
    "faux leather", "synthetic", "acrylic", "viscose", "elastane",
]


def build_color_patterns(df: pd.DataFrame) -> list:
    if "baseColour" not in df.columns:
        print("Warning: no 'baseColour' column found — skipping color patterns.")
        return []
    colors = df["baseColour"].dropna().astype(str).str.strip().unique()
    patterns = [{"label": "COLOR", "pattern": [{"LOWER": word.lower()} for word in color.split()]}
                for color in colors if color]
    print(f"Built {len(patterns)} COLOR patterns from {len(colors)} unique baseColour values.")
    return patterns


def build_brand_patterns(df: pd.DataFrame, min_frequency: int = 30) -> list:
    """Brands aren't a labeled column, but they're reliably the first word (or
    two) of productDisplayName in this dataset (e.g. 'Nike Men Running Shoes').
    We take the first token, count frequency across the catalog, and keep
    ones common enough to be a real recurring brand rather than a one-off
    descriptive word that happened to start a product name."""
    if "productDisplayName" not in df.columns:
        print("Warning: no 'productDisplayName' column found — skipping brand patterns.")
        return []

    first_words = df["productDisplayName"].dropna().astype(str).apply(
        lambda name: name.strip().split()[0] if name.strip() else ""
    )
    counts = Counter(w for w in first_words if w)
    brands = [word for word, count in counts.items() if count >= min_frequency]

    patterns = [{"label": "BRAND", "pattern": [{"LOWER": brand.lower()}]} for brand in brands]
    print(f"Built {len(patterns)} BRAND patterns (first-word frequency >= {min_frequency}). "
          f"Sample: {brands[:10]}")
    return patterns


def build_material_patterns() -> list:
    patterns = [{"label": "MATERIAL", "pattern": [{"LOWER": word} for word in material.split()]}
                for material in MATERIALS]
    print(f"Built {len(patterns)} MATERIAL patterns from curated vocabulary.")
    return patterns


def build_article_type_patterns(df: pd.DataFrame) -> list:
    if "articleType" not in df.columns:
        print("Warning: no 'articleType' column found — skipping article type patterns.")
        return []
    article_types = df["articleType"].dropna().astype(str).str.strip().unique()
    patterns = [{"label": "ARTICLE_TYPE", "pattern": [{"LOWER": word.lower()} for word in atype.split()]}
                for atype in article_types if atype]
    print(f"Built {len(patterns)} ARTICLE_TYPE patterns from {len(article_types)} unique articleType values.")
    return patterns


def main():
    parser = argparse.ArgumentParser(description="Build domain-specific NER patterns from the catalog")
    parser.add_argument("--data-path", type=str, required=True, help="Path to styles.csv")
    parser.add_argument("--output-path", type=str, default="./ner_patterns.json")
    parser.add_argument("--min-brand-frequency", type=int, default=30,
                         help="Minimum occurrences of a first-word for it to be treated as a brand")
    args = parser.parse_args()

    df = pd.read_csv(args.data_path, on_bad_lines="skip")

    patterns = []
    patterns += build_color_patterns(df)
    patterns += build_brand_patterns(df, args.min_brand_frequency)
    patterns += build_material_patterns()
    patterns += build_article_type_patterns(df)

    with open(args.output_path, "w") as f:
        json.dump(patterns, f, indent=2)

    print(f"\nSaved {len(patterns)} total patterns to {args.output_path}")
    print("This file is loaded by app.py's /ner endpoint at startup.")


if __name__ == "__main__":
    main()