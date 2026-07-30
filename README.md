# Smart Inventory Cataloging & Search Assistant

An API-based AI application combining **NLP** and **Computer Vision** for retail inventory management — automatically categorizing, tagging, deduplicating, describing, and searching a product catalog using both product photos and text.

Domain: Inventory Management; Categories: NLP + Computer Vision; 7 sub-tasks; LLMOps with MLflow

---

## 1. Project Overview

| | |
|---|---|
| **Domain** | Inventory Management (Retail / E-commerce Cataloging) |
| **Categories** | Natural Language Processing + Computer Vision |
| **Dataset** | [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (Kaggle) — ~44k products, each with a photo, description, and structured attributes |
| **Sub-tasks** | 7 (5 NLP + 2 CV) — see table below |
| **Unified objective** | Auto-categorize and describe new inventory, flag likely duplicates, and let staff search the catalog in plain language |

### Sub-tasks and models

| # | Category | Sub-task | Model | Endpoint |
|---|----------|----------|-------|----------|
| 1 | NLP | Text Classification | DistilBERT (fine-tuned) | `POST /classify-text` |
| 2 | NLP | Named Entity Recognition | spaCy `EntityRuler` (domain-specific rules) | `POST /ner` |
| 3 | NLP | Summarization | BART-large-CNN | `POST /summarize` |
| 4 | NLP | Text Generation | OpenAI GPT-4o-mini (local Flan-T5 fallback) | `POST /generate-description` |
| 5 | NLP | Question Answering | Sentence-Transformers retrieval + GPT-4o-mini synthesis (RAG) | `POST /qa` |
| 6 | CV | Image Classification | ViT-base (fine-tuned) | `POST /classify-image` |
| 7 | CV | Visual Similarity Search | CLIP ViT-B/32 + FAISS | `POST /visual-search` |

Plus:
- `POST /onboard-item` — orchestrates sub-tasks 1, 2, 4, 6, 7 into the full new-item workflow
- `GET /health` — reports which components are loaded

---

## 2. Project Structure

```
smart_inventor_catalog/
├── app.py                          # FastAPI backend — all endpoints
├── streamlit_app.py                # Streamlit demo UI (calls app.py)
├── .env                            # Environment config (NOT committed to git)
├── .gitignore
│
├── finetune_distilbert_inventory.py  # Fine-tunes DistilBERT for text classification
├── finetune_vit_inventory.py         # Fine-tunes ViT for image classification
├── build_clip_index.py               # Builds the CLIP+FAISS visual search index
├── build_ner_patterns.py             # Builds domain-specific NER patterns
├── build_text_index.py               # Builds the sentence-transformers+FAISS QA index
├── backfill_vit_mlflow_run.py        # Recovers a lost MLflow run from saved artifacts
│
├── styles.csv                      # Dataset metadata (from Kaggle)
├── images/                         # Dataset product photos (from Kaggle)
│
├── distilbert-inventory-classifier/  # Fine-tuned DistilBERT model + label_names.json
├── vit-inventory-classifier/         # Fine-tuned ViT model + label_names.json
├── clip-catalog-index/               # FAISS index + metadata for visual search
├── qa-catalog-index/                 # FAISS index + metadata for QA retrieval
├── ner_patterns.json                 # NER pattern rules
│
├── mlflow.db                       # MLflow tracking store (SQLite)
└── mlruns/                         # MLflow artifacts (models, confusion matrices, reports)
```

---

## 3. Setup

### 3.1 Prerequisites
- Python 3.12
- A dedicated virtual environment is strongly recommended (this project was built and debugged specifically because a shared/base conda environment caused repeated dependency conflicts)
- An OpenAI API key (for the `/generate-description` and `/qa` endpoints — a local fallback model is available if you don't want to use the API)

### 3.2 Create the environment


```
python3 -m venv .venv
source .venv/bin/activate
```

### 3.3 Install dependencies


```
pip install --upgrade pip
pip install "numpy==1.26.4"
pip install fastapi uvicorn python-multipart python-dotenv \
    torch transformers sentence-transformers spacy \
    faiss-cpu openai mlflow scikit-learn pandas \
    matplotlib seaborn pillow tqdm streamlit requests
```

> **Note (macOS / Apple Silicon):** `torch` and `faiss` can conflict over OpenMP threading, causing a segmentation fault. This project's `.env` sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` to work around it — these are loaded automatically by `app.py` at startup.

### 3.4 Get the dataset

Download **Fashion Product Images (Small)** from Kaggle and place `styles.csv` and the `images/` folder at the project root (paths are configurable if you place them elsewhere):


```
kaggle datasets download -d paramaggarwal/fashion-product-images-small
unzip fashion-product-images-small.zip -d .
```

### 3.5 Configure `.env`

Copy the values below into a file named `.env` in the project root (see the committed `.env` for the full version with comments):
```
MODEL_DIR=./distilbert-inventory-classifier
IMAGE_MODEL_DIR=./vit-inventory-classifier
CLIP_INDEX_DIR=./clip-catalog-index
NER_PATTERNS_PATH=./ner_patterns.json
QA_INDEX_DIR=./qa-catalog-index
OPENAI_API_KEY=your_real_key_here
GENERATION_BACKEND=openai
KMP_DUPLICATE_LIB_OK=TRUE
OMP_NUM_THREADS=1
```

---

## 4. Building the models and indexes (one-time)

Run these once, in order. Each supports `--max-samples N` for a quick smoke test before committing to the full run.


```
# 1. Fine-tune the text classifier (fast on CPU)
python finetune_distilbert_inventory.py \
    --data-path ./styles.csv --label-col subCategory \
    --output-dir ./distilbert-inventory-classifier --epochs 4 --run-baseline

# 2. Fine-tune the image classifier (GPU strongly recommended — see note below)
python finetune_vit_inventory.py \
    --data-path ./styles.csv --images-dir ./images --label-col subCategory \
    --output-dir ./vit-inventory-classifier --epochs 5

# 3. Build the visual search index
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python build_clip_index.py \
    --data-path ./styles.csv --images-dir ./images \
    --output-dir ./clip-catalog-index --device cpu

# 4. Build the NER patterns
python build_ner_patterns.py --data-path ./styles.csv --output-path ./ner_patterns.json

# 5. Build the QA retrieval index
python build_text_index.py --data-path ./styles.csv --output-dir ./qa-catalog-index
```

> **GPU note:** step 2 (ViT fine-tuning) took an estimated 10+ hours on a CPU-only laptop; on a free Google Colab T4 GPU it completed in well under an hour. If you don't have a local GPU, run that step in Colab and copy the resulting `vit-inventory-classifier/` folder back into this project.

Each script logs its run to `mlflow.db` (accuracy, F1, precision, recall, confusion matrix, classification report).

---

## 5. Running the application

Two terminals, both with the venv activated (`source .venv/bin/activate`):

**Terminal 1 — backend:**


```
python3 -m uvicorn app:app --port 8000
```

(Omit `--reload` when just demoing — with it, editing/creating unrelated files in the project folder can trigger a full model reload.)

**Terminal 2 — UI:**


```
streamlit run streamlit_app.py
```

Opens automatically at `http://localhost:8501`. If it doesn't, open that URL manually.

**Verify everything loaded:**


```
curl http://localhost:8000/health
```

All of `image_model_loaded`, `clip_index_loaded`, `ner_loaded`, `summarizer_loaded`, `qa_index_loaded` should be `true`, and `generation_backend` should show `"openai"`.

---

## 6. Using the demo

The Streamlit UI has 8 tabs:

1. **🆕 Onboard Item** — the main showcase. Upload a product photo and/or paste a supplier description; the assistant classifies it (by text and by image), checks for duplicates against the existing catalog, extracts attributes, and drafts a catalog description — all in one call.
2. **🏷️ Text Classify** — classify a product description into a category.
3. **🖼️ Image Classify** — classify a product photo into a category.
4. **🔍 Visual Search** — find visually similar existing catalog items from a photo.
5. **🧩 NER** — extract brand/color/material/article-type from text.
6. **📝 Summarize** — condense a long supplier description.
7. **✨ Generate Description** — draft a catalog description from structured attributes.
8. **💬 Catalog Q&A** — ask natural-language questions about the catalog.

Or call the API directly — every endpoint is documented interactively at `http://localhost:8000/docs`.

---

## 7. MLOps / MLflow

View tracked experiments (DistilBERT and ViT fine-tuning runs, metrics, confusion matrices):


```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open `http://localhost:5000`.

**Recovery note:** the ViT model's first successful training run was completed on Google Colab; the live MLflow metrics from that session were lost when the Colab runtime disconnected before they could be copied to persistent storage (only the model artifacts were saved). `backfill_vit_mlflow_run.py` reconstructs a complete, correctly tagged MLflow run from the saved `classification_report.txt`, so the experiment history remains complete despite the incident. This is documented here as a real encountered LLMOps/MLOps consideration: **training metrics need to be persisted independently of the training environment**, not just the model weights.

---

## 8. Known limitations

- **NER is rule-based**, not a learned model — it recognizes only brands/colors/materials/article-types present in its generated pattern file (derived from the catalog's own vocabulary), and won't generalize to entirely novel brand names. This was a deliberate choice: a generic pretrained NER model (e.g. `dslim/bert-base-NER`) is trained for person/organization/location entities, not fashion attributes, and would not have performed meaningfully better.
- **Summarization** only activates for inputs of 40+ words; shorter text (like this dataset's typical short product names) is returned unchanged rather than being forced through a model built for long-document condensation.
- **Text generation and QA** default to the OpenAI API; a local Flan-T5 fallback is available (`GENERATION_BACKEND=local`) but produces lower-quality output.
- **Duplicate detection** is a similarity threshold (default 0.95 cosine similarity on CLIP embeddings), not a certainty — it is a triage signal for human review, not an automatic rejection.
