"""
FastAPI service for the Smart Inventory Cataloging & Search Assistant.

Currently implements:
    POST /classify-text   — predicts product category from free-text description
                             using the DistilBERT model fine-tuned by
                             finetune_distilbert_inventory.py
    GET  /health           — readiness check (confirms model is loaded)

Run:
    uvicorn app:app --reload --port 8000

Then test:
    curl -X POST http://localhost:8000/classify-text \
        -H "Content-Type: application/json" \
        -d '{"text": "Blue cotton slim fit casual shirt for men"}'
"""

import io
import json
import os
import time
from contextlib import asynccontextmanager
from typing import List

from dotenv import load_dotenv

load_dotenv(override=True)  

import faiss
import numpy as np
import openai
import spacy
import torch
from sentence_transformers import SentenceTransformer
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    ViTForImageClassification,
    ViTImageProcessor,
)

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

MODEL_DIR = os.environ.get("MODEL_DIR", "./distilbert-inventory-classifier")
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "64"))
IMAGE_MODEL_DIR = os.environ.get("IMAGE_MODEL_DIR", "./vit-inventory-classifier")
CLIP_INDEX_DIR = os.environ.get("CLIP_INDEX_DIR", "./clip-catalog-index")
NER_PATTERNS_PATH = os.environ.get("NER_PATTERNS_PATH", "./ner_patterns.json")
SUMMARIZATION_MODEL = os.environ.get("SUMMARIZATION_MODEL", "facebook/bart-large-cnn")
ENABLE_SUMMARIZATION = os.environ.get("ENABLE_SUMMARIZATION", "true").lower() == "true"

# Text generation: OpenAI by default (demonstrates real external LLM API
# Falls back to a small local HF seq2seq model if no OPENAI_API_KEY is set,
# so the endpoint still works end-to-end for local demoing without API cost.
GENERATION_BACKEND = os.environ.get("GENERATION_BACKEND", "openai")  # "openai" or "local"
GENERATION_MODEL_OPENAI = os.environ.get("GENERATION_MODEL_OPENAI", "gpt-4o-mini")
GENERATION_MODEL_LOCAL = os.environ.get("GENERATION_MODEL_LOCAL", "google/flan-t5-base")
QA_INDEX_DIR = os.environ.get("QA_INDEX_DIR", "./qa-catalog-index")

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

MIN_WORDS_TO_SUMMARIZE = 40  # inputs shorter than this are returned as-is, not run through the model

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB upload limit
DUPLICATE_SIMILARITY_THRESHOLD = float(os.environ.get("DUPLICATE_SIMILARITY_THRESHOLD", "0.95"))

# Model, tokenizer, and label names are loaded once at startup and kept in
# this dict rather than as globals reassigned inside a function, so their
# state is unambiguous across the module.
ml_state = {}


# --------------------------------------------------------------------------- #
# Lifespan — load the model once when the server starts
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.isdir(MODEL_DIR):
        raise RuntimeError(
            f"MODEL_DIR '{MODEL_DIR}' not found. Set the MODEL_DIR environment "
            f"variable to the --output-dir you passed to finetune_distilbert_inventory.py, "
            f"e.g.: MODEL_DIR=./distilbert-inventory-classifier uvicorn app:app --reload"
        )

    label_path = os.path.join(MODEL_DIR, "label_names.json")
    if not os.path.isfile(label_path):
        raise RuntimeError(
            f"'label_names.json' not found in {MODEL_DIR}. This file is written by "
            f"the fine-tuning script — make sure MODEL_DIR points at that script's --output-dir."
        )

    print(f"Loading model from {MODEL_DIR} onto device '{DEVICE}'...")
    ml_state["tokenizer"] = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    ml_state["model"] = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    ml_state["model"].eval()

    with open(label_path) as f:
        ml_state["label_names"] = json.load(f)

    print(f"Text model loaded. {len(ml_state['label_names'])} classes: {ml_state['label_names']}")

    # Image model is optional at startup — /classify-text should still work
    # even if the ViT fine-tune hasn't been run yet. /classify-image will
    # return a clear 503 if it wasn't loaded.
    image_label_path = os.path.join(IMAGE_MODEL_DIR, "label_names.json")
    if os.path.isdir(IMAGE_MODEL_DIR) and os.path.isfile(image_label_path):
        print(f"Loading image model from {IMAGE_MODEL_DIR} onto device '{DEVICE}'...")
        ml_state["image_processor"] = ViTImageProcessor.from_pretrained(IMAGE_MODEL_DIR)
        ml_state["image_model"] = ViTForImageClassification.from_pretrained(IMAGE_MODEL_DIR).to(DEVICE)
        ml_state["image_model"].eval()
        with open(image_label_path) as f:
            ml_state["image_label_names"] = json.load(f)
        print(f"Image model loaded. {len(ml_state['image_label_names'])} classes.")
    else:
        print(
            f"No image model found at IMAGE_MODEL_DIR='{IMAGE_MODEL_DIR}'. "
            f"/classify-image will return 503 until you run finetune_vit_inventory.py "
            f"and set IMAGE_MODEL_DIR to its --output-dir."
        )

    # CLIP index is also optional at startup — /visual-search returns a clear
    # 503 until build_clip_index.py has been run.
    clip_index_path = os.path.join(CLIP_INDEX_DIR, "catalog.index")
    clip_metadata_path = os.path.join(CLIP_INDEX_DIR, "metadata.json")
    clip_config_path = os.path.join(CLIP_INDEX_DIR, "index_config.json")

    if all(os.path.isfile(p) for p in (clip_index_path, clip_metadata_path, clip_config_path)):
        with open(clip_config_path) as f:
            clip_config = json.load(f)
        clip_model_name = clip_config["model_name"]

        print(f"Loading CLIP model '{clip_model_name}' and catalog index from {CLIP_INDEX_DIR}...")
        ml_state["clip_processor"] = CLIPProcessor.from_pretrained(clip_model_name)
        ml_state["clip_model"] = CLIPModel.from_pretrained(clip_model_name).to(DEVICE)
        ml_state["clip_model"].eval()
        ml_state["clip_index"] = faiss.read_index(clip_index_path)
        with open(clip_metadata_path) as f:
            ml_state["clip_metadata"] = json.load(f)
        print(f"Catalog index loaded: {ml_state['clip_index'].ntotal} items.")
    else:
        print(
            f"No CLIP catalog index found at CLIP_INDEX_DIR='{CLIP_INDEX_DIR}'. "
            f"/visual-search will return 503 until you run build_clip_index.py "
            f"and set CLIP_INDEX_DIR to its --output-dir."
        )

    # NER is also optional at startup — /ner returns a clear 503 until
    # build_ner_patterns.py has been run.
    if os.path.isfile(NER_PATTERNS_PATH):
        print(f"Loading NER patterns from {NER_PATTERNS_PATH}...")
        with open(NER_PATTERNS_PATH) as f:
            ner_patterns = json.load(f)
        nlp = spacy.blank("en")
        ruler = nlp.add_pipe("entity_ruler")
        ruler.add_patterns(ner_patterns)
        ml_state["ner_nlp"] = nlp
        print(f"NER ready with {len(ner_patterns)} patterns.")
    else:
        print(
            f"No NER patterns found at NER_PATTERNS_PATH='{NER_PATTERNS_PATH}'. "
            f"/ner will return 503 until you run build_ner_patterns.py."
        )

    # Summarization is also optional at startup — it's a ~1.6GB model
    # (facebook/bart-large-cnn), so allow disabling it via ENABLE_SUMMARIZATION
    # for faster local iteration when you don't need this endpoint yet.

    
    if ENABLE_SUMMARIZATION:
        print(f"Loading summarization model '{SUMMARIZATION_MODEL}'...")
        ml_state["summarizer_tokenizer"] = AutoTokenizer.from_pretrained(SUMMARIZATION_MODEL)
        ml_state["summarizer_model"] = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZATION_MODEL).to(DEVICE)
        ml_state["summarizer_model"].eval()
        print("Summarization model loaded.")
    else:
        print("ENABLE_SUMMARIZATION=false — /summarize will return 503.")

    # Text generation: try OpenAI first if requested and a key is present;
    # otherwise (or if explicitly set to "local") load a small local model.
    # This is decided once at startup, not per-request, so every call to
    # /generate-description behaves consistently within a given run.
    if GENERATION_BACKEND == "openai" and os.environ.get("OPENAI_API_KEY"):
        ml_state["generation_backend"] = "openai"
        ml_state["openai_client"] = openai.OpenAI()  # reads OPENAI_API_KEY from env automatically
        print(f"Text generation backend: OpenAI ({GENERATION_MODEL_OPENAI})")
    elif GENERATION_BACKEND == "openai":
        print(
            "GENERATION_BACKEND=openai but OPENAI_API_KEY is not set. "
            "Falling back to local model. Set OPENAI_API_KEY to use the OpenAI backend instead."
        )
        ml_state["generation_backend"] = "local"
        ml_state["generation_tokenizer"] = AutoTokenizer.from_pretrained(GENERATION_MODEL_LOCAL)
        ml_state["generation_model"] = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL_LOCAL).to(DEVICE)
        ml_state["generation_model"].eval()
        print(f"Text generation backend: local ({GENERATION_MODEL_LOCAL})")
    else:
        ml_state["generation_backend"] = "local"
        print(f"Loading local text generation model '{GENERATION_MODEL_LOCAL}'...")
        ml_state["generation_tokenizer"] = AutoTokenizer.from_pretrained(GENERATION_MODEL_LOCAL)
        ml_state["generation_model"] = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL_LOCAL).to(DEVICE)
        ml_state["generation_model"].eval()
        print(f"Text generation backend: local ({GENERATION_MODEL_LOCAL})")

    # QA retrieval index is also optional at startup — /qa returns a clear
    # 503 until build_text_index.py has been run.
    qa_index_path = os.path.join(QA_INDEX_DIR, "catalog_text.index")
    qa_metadata_path = os.path.join(QA_INDEX_DIR, "metadata.json")
    qa_config_path = os.path.join(QA_INDEX_DIR, "index_config.json")

    if all(os.path.isfile(p) for p in (qa_index_path, qa_metadata_path, qa_config_path)):
        with open(qa_config_path) as f:
            qa_config = json.load(f)
        print(f"Loading QA retrieval model '{qa_config['model_name']}' and text index from {QA_INDEX_DIR}...")
        ml_state["qa_encoder"] = SentenceTransformer(qa_config["model_name"])
        ml_state["qa_index"] = faiss.read_index(qa_index_path)
        with open(qa_metadata_path) as f:
            ml_state["qa_metadata"] = json.load(f)
        print(f"QA retrieval index loaded: {ml_state['qa_index'].ntotal} items.")
    else:
        print(
            f"No QA text index found at QA_INDEX_DIR='{QA_INDEX_DIR}'. "
            f"/qa will return 503 until you run build_text_index.py and set QA_INDEX_DIR to its --output-dir."
        )

    yield  

    ml_state.clear()


app = FastAPI(
    title="Smart Inventory Cataloging & Search Assistant — Text Classification",
    description="Serves the fine-tuned DistilBERT product-category classifier.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Request / response schemas
# --------------------------------------------------------------------------- #

class ClassifyTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000,
                       description="Product description / name to classify")
    top_k: int = Field(3, ge=1, le=10,
                        description="Number of top predictions to return")


class Prediction(BaseModel):
    label: str
    confidence: float


class ClassifyTextResponse(BaseModel):
    text: str
    predicted_label: str
    confidence: float
    top_k: List[Prediction]
    latency_ms: float


class ClassifyImageResponse(BaseModel):
    filename: str
    predicted_label: str
    confidence: float
    top_k: List[Prediction]
    latency_ms: float


class VisualSearchMatch(BaseModel):
    id: int
    product_name: str
    master_category: str
    sub_category: str
    similarity: float


class VisualSearchResponse(BaseModel):
    filename: str
    matches: List[VisualSearchMatch]
    possible_duplicate: bool
    latency_ms: float


class NERRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000,
                       description="Product description to extract attributes from")


class ExtractedEntity(BaseModel):
    text: str
    label: str  # COLOR, BRAND, MATERIAL, or ARTICLE_TYPE


class NERResponse(BaseModel):
    text: str
    entities: List[ExtractedEntity]
    latency_ms: float


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                       description="Long-form supplier text / product description to condense")
    max_length: int = Field(60, ge=10, le=200, description="Max summary length in tokens")
    min_length: int = Field(15, ge=5, le=100, description="Min summary length in tokens")


class SummarizeResponse(BaseModel):
    original_text: str
    summary: str
    was_summarized: bool  # false if input was too short and returned as-is
    original_word_count: int
    latency_ms: float


class GenerateDescriptionRequest(BaseModel):
    brand: str | None = Field(None, description="e.g. 'Nike'")
    color: str | None = Field(None, description="e.g. 'Blue'")
    material: str | None = Field(None, description="e.g. 'Cotton'")
    article_type: str | None = Field(None, description="e.g. 'Track Jacket'")
    master_category: str | None = Field(None, description="e.g. 'Apparel'")
    sub_category: str | None = Field(None, description="e.g. 'Topwear'")
    gender: str | None = Field(None, description="e.g. 'Men'")
    usage: str | None = Field(None, description="e.g. 'Sports'")
    season: str | None = Field(None, description="e.g. 'Summer'")
    extra_context: str | None = Field(None, max_length=500,
                                       description="Any additional supplier notes to incorporate")


class GenerateDescriptionResponse(BaseModel):
    attributes_used: dict
    generated_description: str
    backend: str  # "openai" or "local"
    latency_ms: float


class QARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500,
                           description="Natural-language question about the catalog")
    top_k: int = Field(5, ge=1, le=20, description="Number of catalog items to retrieve as context")


class QASourceItem(BaseModel):
    id: int
    product_name: str
    master_category: str
    sub_category: str
    similarity: float


class QAResponse(BaseModel):
    question: str
    answer: str
    sources: List[QASourceItem]
    backend: str
    latency_ms: float


class OnboardItemResponse(BaseModel):
    # Classification
    text_predicted_category: str | None = None
    image_predicted_category: str | None = None
    classifier_agreement: bool | None = None  # None if only one of text/image was provided

    # Deduplication
    possible_duplicate: bool | None = None
    similar_existing_items: List[VisualSearchMatch] = []

    # Extracted attributes
    extracted_entities: List[ExtractedEntity] = []

    # Final output
    generated_description: str
    generation_backend: str

    warnings: List[str] = []
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_dir: str
    device: str
    num_labels: int
    image_model_loaded: bool
    image_num_labels: int = 0
    clip_index_loaded: bool = False
    clip_catalog_size: int = 0
    ner_loaded: bool = False
    summarizer_loaded: bool = False
    generation_backend: str = "none"
    qa_index_loaded: bool = False
    qa_catalog_size: int = 0


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.get("/health", response_model=HealthResponse)
def health():
    if "model" not in ml_state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="ok",
        model_dir=MODEL_DIR,
        device=DEVICE,
        num_labels=len(ml_state["label_names"]),
        image_model_loaded="image_model" in ml_state,
        image_num_labels=len(ml_state.get("image_label_names", [])),
        clip_index_loaded="clip_index" in ml_state,
        clip_catalog_size=ml_state["clip_index"].ntotal if "clip_index" in ml_state else 0,
        ner_loaded="ner_nlp" in ml_state,
        summarizer_loaded="summarizer_model" in ml_state,
        generation_backend=ml_state.get("generation_backend", "none"),
        qa_index_loaded="qa_index" in ml_state,
        qa_catalog_size=ml_state["qa_index"].ntotal if "qa_index" in ml_state else 0,
    )


def _classify_text_core(text: str, top_k: int) -> tuple[list, float]:
    """Core text classification logic, shared by /classify-text and /onboard-item."""
    start = time.perf_counter()

    tokenizer = ml_state["tokenizer"]
    model = ml_state["model"]
    label_names = ml_state["label_names"]

    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze(0)

    k = min(top_k, len(label_names))
    top_probs, top_indices = torch.topk(probs, k=k)

    predictions = [
        Prediction(label=label_names[idx.item()], confidence=round(prob.item(), 4))
        for prob, idx in zip(top_probs, top_indices)
    ]

    latency_ms = (time.perf_counter() - start) * 1000
    return predictions, latency_ms


@app.post("/classify-text", response_model=ClassifyTextResponse)
def classify_text(request: ClassifyTextRequest):
    if "model" not in ml_state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty after stripping whitespace")

    predictions, latency_ms = _classify_text_core(text, request.top_k)

    return ClassifyTextResponse(
        text=text,
        predicted_label=predictions[0].label,
        confidence=predictions[0].confidence,
        top_k=predictions,
        latency_ms=round(latency_ms, 2),
    )


def _classify_image_core(image: Image.Image, top_k: int) -> tuple[list, float]:
    """Core image classification logic, shared by /classify-image and /onboard-item."""
    start = time.perf_counter()

    processor = ml_state["image_processor"]
    model = ml_state["image_model"]
    label_names = ml_state["image_label_names"]

    inputs = processor(images=image, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze(0)

    k = min(top_k, len(label_names))
    top_probs, top_indices = torch.topk(probs, k=k)

    predictions = [
        Prediction(label=label_names[idx.item()], confidence=round(prob.item(), 4))
        for prob, idx in zip(top_probs, top_indices)
    ]

    latency_ms = (time.perf_counter() - start) * 1000
    return predictions, latency_ms


@app.post("/classify-image", response_model=ClassifyImageResponse)
async def classify_image(file: UploadFile = File(...), top_k: int = 3):
    if "image_model" not in ml_state:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Image model not loaded. Run finetune_vit_inventory.py and set "
                f"IMAGE_MODEL_DIR to its --output-dir (currently '{IMAGE_MODEL_DIR}')."
            ),
        )

    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{file.content_type}'. Upload a JPEG or PNG image.",
        )

    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MB limit.")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=422, detail="Could not read the uploaded file as an image.")

    if not 1 <= top_k <= 10:
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 10.")

    predictions, latency_ms = _classify_image_core(image, top_k)

    return ClassifyImageResponse(
        filename=file.filename,
        predicted_label=predictions[0].label,
        confidence=predictions[0].confidence,
        top_k=predictions,
        latency_ms=round(latency_ms, 2),
    )


def _visual_search_core(image: Image.Image, top_k: int) -> tuple[list, bool, float]:
    """Core visual similarity search logic, shared by /visual-search and /onboard-item."""
    start = time.perf_counter()

    processor = ml_state["clip_processor"]
    model = ml_state["clip_model"]
    index = ml_state["clip_index"]
    metadata = ml_state["clip_metadata"]

    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
        pooled_output = vision_outputs.pooler_output
        features = model.visual_projection(pooled_output)
        features = features / features.norm(p=2, dim=-1, keepdim=True)

    query_vector = features.cpu().numpy().astype("float32")
    k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vector, k=k)

    matches = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:  # FAISS returns -1 for unfilled slots if k > ntotal
            continue
        item = metadata[idx]
        matches.append(VisualSearchMatch(
            id=item["id"],
            product_name=item.get("productDisplayName", ""),
            master_category=item.get("masterCategory", ""),
            sub_category=item.get("subCategory", ""),
            similarity=round(float(score), 4),
        ))

    possible_duplicate = bool(matches) and matches[0].similarity >= DUPLICATE_SIMILARITY_THRESHOLD
    latency_ms = (time.perf_counter() - start) * 1000
    return matches, possible_duplicate, latency_ms


@app.post("/visual-search", response_model=VisualSearchResponse)
async def visual_search(file: UploadFile = File(...), top_k: int = 5):
    if "clip_index" not in ml_state:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Catalog index not loaded. Run build_clip_index.py and set "
                f"CLIP_INDEX_DIR to its --output-dir (currently '{CLIP_INDEX_DIR}')."
            ),
        )

    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{file.content_type}'. Upload a JPEG or PNG image.",
        )

    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MB limit.")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=422, detail="Could not read the uploaded file as an image.")

    if not 1 <= top_k <= 20:
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 20.")

    matches, possible_duplicate, latency_ms = _visual_search_core(image, top_k)

    return VisualSearchResponse(
        filename=file.filename,
        matches=matches,
        possible_duplicate=possible_duplicate,
        latency_ms=round(latency_ms, 2),
    )


def _ner_core(text: str) -> tuple[list, float]:
    """Core NER logic, shared by /ner and /onboard-item."""
    start = time.perf_counter()
    doc = ml_state["ner_nlp"](text)
    entities = [ExtractedEntity(text=ent.text, label=ent.label_) for ent in doc.ents]
    latency_ms = (time.perf_counter() - start) * 1000
    return entities, latency_ms


@app.post("/ner", response_model=NERResponse)
def extract_entities(request: NERRequest):
    if "ner_nlp" not in ml_state:
        raise HTTPException(
            status_code=503,
            detail="NER patterns not loaded. Run build_ner_patterns.py and set NER_PATTERNS_PATH to its --output-path.",
        )

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty after stripping whitespace")

    entities, latency_ms = _ner_core(text)

    return NERResponse(text=text, entities=entities, latency_ms=round(latency_ms, 2))


@app.post("/summarize", response_model=SummarizeResponse)
def summarize_text(request: SummarizeRequest):
    if "summarizer_model" not in ml_state:
        raise HTTPException(
            status_code=503,
            detail="Summarization model not loaded. Set ENABLE_SUMMARIZATION=true (the default) at startup.",
        )

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty after stripping whitespace")

    if request.min_length >= request.max_length:
        raise HTTPException(status_code=422, detail="min_length must be less than max_length")

    word_count = len(text.split())
    start = time.perf_counter()

    # Short inputs (e.g. this dataset's typical short productDisplayName
    # strings) don't need summarizing and can confuse a model tuned for
    # long-document condensation — just return them as-is.
    if word_count < MIN_WORDS_TO_SUMMARIZE:
        latency_ms = (time.perf_counter() - start) * 1000
        return SummarizeResponse(
            original_text=text,
            summary=text,
            was_summarized=False,
            original_word_count=word_count,
            latency_ms=round(latency_ms, 2),
        )

    tokenizer = ml_state["summarizer_tokenizer"]
    model = ml_state["summarizer_model"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,  # BART's input limit is 1024 tokens; longer text gets truncated rather than erroring
        max_length=1024,
    ).to(DEVICE)

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=request.max_length,
            min_length=request.min_length,
            num_beams=4,
            early_stopping=True,
        )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()

    latency_ms = (time.perf_counter() - start) * 1000

    return SummarizeResponse(
        original_text=text,
        summary=summary,
        was_summarized=True,
        original_word_count=word_count,
        latency_ms=round(latency_ms, 2),
    )


def _build_generation_prompt(attrs: dict, extra_context: str | None) -> str:
    attr_lines = [f"- {key.replace('_', ' ').title()}: {value}" for key, value in attrs.items() if value]
    attr_block = "\n".join(attr_lines) if attr_lines else "(no structured attributes provided)"
    context_block = f"\nAdditional supplier notes: {extra_context}" if extra_context else ""
    return (
        "Write a concise, appealing e-commerce product description (2-3 sentences) "
        "for a retail catalog listing, based on these attributes:\n\n"
        f"{attr_block}{context_block}\n\n"
        "Do not invent attributes that weren't given. Write only the description, no preamble."
    )


def _generate_text_core(prompt: str, max_tokens: int = 120, temperature: float = 0.7) -> tuple[str, str]:
    """Core generation call, shared by /generate-description, /qa, and /onboard-item.
    Uses whichever backend (openai or local) was selected at startup."""
    backend = ml_state["generation_backend"]

    if backend == "openai":
        client = ml_state["openai_client"]
        try:
            completion = client.chat.completions.create(
                model=GENERATION_MODEL_OPENAI,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            generated_text = completion.choices[0].message.content.strip()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"OpenAI API call failed: {e}")
    else:
        tokenizer = ml_state["generation_tokenizer"]
        model = ml_state["generation_model"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=min(max_tokens, 150), num_beams=4, early_stopping=True
            )
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    return generated_text, backend


@app.post("/generate-description", response_model=GenerateDescriptionResponse)
def generate_description(request: GenerateDescriptionRequest):
    if "generation_backend" not in ml_state:
        raise HTTPException(status_code=503, detail="Text generation backend not initialized.")

    attrs = {
        "brand": request.brand,
        "color": request.color,
        "material": request.material,
        "article_type": request.article_type,
        "master_category": request.master_category,
        "sub_category": request.sub_category,
        "gender": request.gender,
        "usage": request.usage,
        "season": request.season,
    }
    if not any(attrs.values()) and not request.extra_context:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one attribute or extra_context to generate a description from.",
        )

    start = time.perf_counter()
    prompt = _build_generation_prompt(attrs, request.extra_context)
    generated_text, backend = _generate_text_core(prompt, max_tokens=120, temperature=0.7)
    latency_ms = (time.perf_counter() - start) * 1000

    return GenerateDescriptionResponse(
        attributes_used={k: v for k, v in attrs.items() if v},
        generated_description=generated_text,
        backend=backend,
        latency_ms=round(latency_ms, 2),
    )


def _build_qa_prompt(question: str, retrieved_items: list) -> str:
    context_lines = []
    for item in retrieved_items:
        context_lines.append(
            f"- {item.get('productDisplayName', '')} "
            f"(category: {item.get('masterCategory', '')}/{item.get('subCategory', '')}, "
            f"color: {item.get('baseColour', '')}, gender: {item.get('gender', '')})"
        )
    context_block = "\n".join(context_lines) if context_lines else "(no matching catalog items found)"
    return (
        "Answer the question below using ONLY the catalog items listed as context. "
        "If the context doesn't contain enough information to answer confidently, say so — "
        "do not make up information not present in the context.\n\n"
        f"Catalog items:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely in 1-2 sentences."
    )


@app.post("/qa", response_model=QAResponse)
def answer_question(request: QARequest):
    if "qa_index" not in ml_state:
        raise HTTPException(
            status_code=503,
            detail=(
                f"QA index not loaded. Run build_text_index.py and set "
                f"QA_INDEX_DIR to its --output-dir (currently '{QA_INDEX_DIR}')."
            ),
        )
    if "generation_backend" not in ml_state:
        raise HTTPException(status_code=503, detail="Text generation backend not initialized.")

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty after stripping whitespace")

    start = time.perf_counter()

    encoder = ml_state["qa_encoder"]
    index = ml_state["qa_index"]
    metadata = ml_state["qa_metadata"]

    query_vector = encoder.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    k = min(request.top_k, index.ntotal)
    scores, indices = index.search(query_vector, k=k)

    retrieved_items = []
    sources = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        item = metadata[idx]
        retrieved_items.append(item)
        sources.append(QASourceItem(
            id=item.get("id", -1),
            product_name=item.get("productDisplayName", ""),
            master_category=item.get("masterCategory", ""),
            sub_category=item.get("subCategory", ""),
            similarity=round(float(score), 4),
        ))

    prompt = _build_qa_prompt(question, retrieved_items)

    answer, backend = _generate_text_core(prompt, max_tokens=150, temperature=0.3)

    latency_ms = (time.perf_counter() - start) * 1000

    return QAResponse(
        question=question,
        answer=answer,
        sources=sources,
        backend=backend,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/onboard-item", response_model=OnboardItemResponse)
async def onboard_item(
    file: UploadFile | None = File(None),
    description: str | None = Form(None),
):
    """
    Orchestrates the full new-inventory-item workflow described in the
    project design doc:

        image  --> classify-image
        text   --> classify-text, NER
        image  --> visual-search (duplicate check)
        text   --> summarize (if long)
        (all)  --> generate-description

    At least one of `file` (product photo) or `description` (supplier text)
    must be provided. Each component only runs if both its model is loaded
    AND its corresponding input was provided, so this degrades gracefully
    rather than failing outright if e.g. only a photo is available.
    """
    if file is None and not (description and description.strip()):
        raise HTTPException(
            status_code=422,
            detail="Provide at least a product photo (file) or a supplier description (description).",
        )

    start = time.perf_counter()
    warnings: list[str] = []

    text = description.strip() if description else None
    image = None

    if file is not None:
        if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported content type '{file.content_type}'. Upload a JPEG or PNG image.",
            )
        raw = await file.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MB limit.")
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except UnidentifiedImageError:
            raise HTTPException(status_code=422, detail="Could not read the uploaded file as an image.")

    # ---- Step 1: classification (text and/or image) ---- #
    text_category = None
    image_category = None

    if text and "model" in ml_state:
        text_predictions, _ = _classify_text_core(text, top_k=1)
        text_category = text_predictions[0].label
    elif text:
        warnings.append("Text classifier not loaded — skipped text classification.")

    if image is not None and "image_model" in ml_state:
        image_predictions, _ = _classify_image_core(image, top_k=1)
        image_category = image_predictions[0].label
    elif image is not None:
        warnings.append("Image classifier not loaded — skipped image classification.")

    classifier_agreement = None
    if text_category and image_category:
        classifier_agreement = (text_category == image_category)
        if not classifier_agreement:
            warnings.append(
                f"Text and image classifiers disagree ('{text_category}' vs '{image_category}') — "
                f"flagging for manual review."
            )

    # ---- Step 2: duplicate check via visual search (image only) ---- #
    possible_duplicate = None
    similar_items = []
    if image is not None and "clip_index" in ml_state:
        matches, possible_duplicate, _ = _visual_search_core(image, top_k=5)
        similar_items = matches
        if possible_duplicate:
            warnings.append(
                f"Possible duplicate: {round(similar_items[0].similarity * 100, 1)}% visually similar "
                f"to existing item '{similar_items[0].product_name}' (id={similar_items[0].id})."
            )
    elif image is not None:
        warnings.append("Catalog visual index not loaded — skipped duplicate check.")

    # ---- Step 3: NER (text only) ---- #
    entities = []
    if text and "ner_nlp" in ml_state:
        entities, _ = _ner_core(text)
    elif text:
        warnings.append("NER not loaded — skipped attribute extraction.")

    # ---- Step 4: summarize supplier text if it's long (text only) ---- #
    context_for_generation = text
    if text and "summarizer_model" in ml_state and len(text.split()) >= MIN_WORDS_TO_SUMMARIZE:
        tokenizer = ml_state["summarizer_tokenizer"]
        summarizer_model = ml_state["summarizer_model"]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
        with torch.no_grad():
            summary_ids = summarizer_model.generate(**inputs, max_length=60, min_length=15, num_beams=4)
        context_for_generation = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()

    # ---- Step 5: generate the final catalog description ---- #
    final_category = image_category or text_category
    attrs_from_ner = {ent.label.lower(): ent.text for ent in entities}  # last one wins per label, good enough here
    attrs = {
        "brand": attrs_from_ner.get("brand"),
        "color": attrs_from_ner.get("color"),
        "material": attrs_from_ner.get("material"),
        "article_type": attrs_from_ner.get("article_type") or final_category,
        "sub_category": final_category,
    }

    if "generation_backend" in ml_state:
        prompt = _build_generation_prompt(attrs, context_for_generation)
        generated_description, generation_backend = _generate_text_core(prompt, max_tokens=120, temperature=0.7)
    else:
        generated_description = "(generation backend not available)"
        generation_backend = "none"
        warnings.append("Text generation backend not loaded — could not draft a description.")

    latency_ms = (time.perf_counter() - start) * 1000

    return OnboardItemResponse(
        text_predicted_category=text_category,
        image_predicted_category=image_category,
        classifier_agreement=classifier_agreement,
        possible_duplicate=possible_duplicate,
        similar_existing_items=similar_items,
        extracted_entities=entities,
        generated_description=generated_description,
        generation_backend=generation_backend,
        warnings=warnings,
        latency_ms=round(latency_ms, 2),
    )