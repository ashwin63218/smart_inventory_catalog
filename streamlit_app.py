"""
Streamlit demo UI for the Smart Inventory Cataloging & Search Assistant.

This is a thin client over the FastAPI backend (app.py) — it makes HTTP
requests to each endpoint and renders the results. Run app.py first, then
this file in a separate terminal.

Usage:
    # Terminal 1:
    python3 -m uvicorn app:app --reload --port 8000

    # Terminal 2:
    streamlit run streamlit_app.py

Requires:
    pip install streamlit requests --break-system-packages
"""

import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Smart Inventory Cataloging & Search Assistant",
    page_icon="📦",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def api_get(path: str):
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", timeout=15)
        return resp
    except requests.exceptions.ConnectionError:
        st.error(
            f"Could not connect to the API at {API_BASE_URL}. "
            f"Make sure app.py is running: `python3 -m uvicorn app:app --reload --port 8000`"
        )
        return None


def api_post_json(path: str, payload: dict, timeout: int = 60):
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
        return resp
    except requests.exceptions.ConnectionError:
        st.error(
            f"Could not connect to the API at {API_BASE_URL}. "
            f"Make sure app.py is running: `python3 -m uvicorn app:app --reload --port 8000`"
        )
        return None
    except requests.exceptions.Timeout:
        st.error("Request timed out — the model may still be loading, or the input was too large. Try again.")
        return None


def api_post_multipart(path: str, files: dict = None, data: dict = None, timeout: int = 60):
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", files=files, data=data, timeout=timeout)
        return resp
    except requests.exceptions.ConnectionError:
        st.error(
            f"Could not connect to the API at {API_BASE_URL}. "
            f"Make sure app.py is running: `python3 -m uvicorn app:app --reload --port 8000`"
        )
        return None
    except requests.exceptions.Timeout:
        st.error("Request timed out — the model may still be loading, or the input was too large. Try again.")
        return None


def show_error_response(resp):
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    st.error(f"API error ({resp.status_code}): {detail}")


# --------------------------------------------------------------------------- #
# Sidebar — backend health
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("📦 Inventory Assistant")
    st.caption("Smart Inventory Cataloging & Search Assistant")
    st.divider()

    st.subheader("Backend status")
    health_resp = api_get("/health")
    if health_resp is not None and health_resp.status_code == 200:
        h = health_resp.json()
        st.success("Connected")
        status_rows = [
            ("Text classifier", True, f"{h.get('num_labels', 0)} classes"),
            ("Image classifier", h.get("image_model_loaded", False), f"{h.get('image_num_labels', 0)} classes"),
            ("Visual search index", h.get("clip_index_loaded", False), f"{h.get('clip_catalog_size', 0)} items"),
            ("NER", h.get("ner_loaded", False), ""),
            ("Summarizer", h.get("summarizer_loaded", False), ""),
            ("Text generation", h.get("generation_backend", "none") != "none", h.get("generation_backend", "")),
            ("QA index", h.get("qa_index_loaded", False), f"{h.get('qa_catalog_size', 0)} items"),
        ]
        for name, loaded, note in status_rows:
            icon = "✅" if loaded else "⬜"
            st.caption(f"{icon} {name} {f'({note})' if note else ''}")
    elif health_resp is not None:
        st.error(f"Backend returned status {health_resp.status_code}")
    st.divider()
    st.caption(f"API: `{API_BASE_URL}`")


# --------------------------------------------------------------------------- #
# Main tabs
# --------------------------------------------------------------------------- #

st.title("Smart Inventory Cataloging & Search Assistant")
st.caption("NLP + Computer Vision pipeline for retail inventory cataloging, deduplication, and search.")

tabs = st.tabs([
    "🆕 Onboard Item",
    "🏷️ Text Classify",
    "🖼️ Image Classify",
    "🔍 Visual Search",
    "🧩 NER",
    "📝 Summarize",
    "✨ Generate Description",
    "💬 Catalog Q&A",
])

# ---- Tab 1: Onboard Item (orchestration demo) ---- #
with tabs[0]:
    st.subheader("Onboard a new inventory item")
    st.write("Upload a product photo and/or supplier description — the assistant classifies it, "
             "checks for duplicates, extracts attributes, and drafts a catalog description.")

    col1, col2 = st.columns(2)
    with col1:
        onboard_file = st.file_uploader("Product photo", type=["jpg", "jpeg", "png"], key="onboard_file")
        if onboard_file:
            st.image(onboard_file, caption="Uploaded photo", width=250)
    with col2:
        onboard_description = st.text_area(
            "Supplier description (optional)",
            placeholder="e.g. A vibrant blue polyester jersey for men, perfect for cricket season...",
            height=150,
        )

    if st.button("Onboard this item", type="primary"):
        if not onboard_file and not onboard_description.strip():
            st.warning("Provide at least a photo or a description.")
        else:
            with st.spinner("Running full pipeline..."):
                files = {"file": (onboard_file.name, onboard_file.getvalue(), onboard_file.type)} if onboard_file else None
                data = {"description": onboard_description.strip()} if onboard_description.strip() else None
                resp = api_post_multipart("/onboard-item", files=files, data=data)

            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Text category", result.get("text_predicted_category") or "—")
                    c2.metric("Image category", result.get("image_predicted_category") or "—")
                    agreement = result.get("classifier_agreement")
                    c3.metric("Classifiers agree?", "✅ Yes" if agreement else ("❌ No" if agreement is False else "—"))

                    if result.get("possible_duplicate"):
                        st.warning("⚠️ Possible duplicate detected — see similar items below.")
                    if result.get("warnings"):
                        for w in result["warnings"]:
                            st.info(w)

                    st.subheader("Generated catalog description")
                    st.success(result.get("generated_description", ""))
                    st.caption(f"Backend: {result.get('generation_backend')} | Latency: {result.get('latency_ms')} ms")

                    if result.get("extracted_entities"):
                        st.subheader("Extracted attributes")
                        for ent in result["extracted_entities"]:
                            st.write(f"**{ent['label']}**: {ent['text']}")

                    if result.get("similar_existing_items"):
                        st.subheader("Similar existing catalog items")
                        for item in result["similar_existing_items"]:
                            st.write(
                                f"- {item['product_name']} "
                                f"({item['master_category']}/{item['sub_category']}) — "
                                f"{item['similarity']*100:.1f}% similar"
                            )
                else:
                    show_error_response(resp)

# ---- Tab 2: Text Classification ---- #
with tabs[1]:
    st.subheader("Classify a product description")
    text_input = st.text_input("Product description", placeholder="e.g. Blue cotton slim fit casual shirt for men")
    if st.button("Classify text"):
        if not text_input.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("Classifying..."):
                resp = api_post_json("/classify-text", {"text": text_input, "top_k": 5})
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(f"Predicted: **{result['predicted_label']}** ({result['confidence']*100:.1f}% confidence)")
                    st.write("Top-5 predictions:")
                    for p in result["top_k"]:
                        st.progress(p["confidence"], text=f"{p['label']} — {p['confidence']*100:.1f}%")
                    st.caption(f"Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)

# ---- Tab 3: Image Classification ---- #
with tabs[2]:
    st.subheader("Classify a product photo")
    image_file = st.file_uploader("Product photo", type=["jpg", "jpeg", "png"], key="classify_image_file")
    if image_file:
        st.image(image_file, width=250)
    if st.button("Classify image"):
        if not image_file:
            st.warning("Upload an image first.")
        else:
            with st.spinner("Classifying..."):
                files = {"file": (image_file.name, image_file.getvalue(), image_file.type)}
                resp = api_post_multipart("/classify-image", files=files)
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(f"Predicted: **{result['predicted_label']}** ({result['confidence']*100:.1f}% confidence)")
                    for p in result["top_k"]:
                        st.progress(p["confidence"], text=f"{p['label']} — {p['confidence']*100:.1f}%")
                    st.caption(f"Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)

# ---- Tab 4: Visual Search ---- #
with tabs[3]:
    st.subheader("Find visually similar catalog items")
    vs_file = st.file_uploader("Product photo", type=["jpg", "jpeg", "png"], key="vs_file")
    if vs_file:
        st.image(vs_file, width=250)
    if st.button("Search catalog"):
        if not vs_file:
            st.warning("Upload an image first.")
        else:
            with st.spinner("Searching catalog..."):
                files = {"file": (vs_file.name, vs_file.getvalue(), vs_file.type)}
                resp = api_post_multipart("/visual-search", files=files)
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    if result.get("possible_duplicate"):
                        st.warning("⚠️ Possible duplicate of an existing catalog item.")
                    st.write("Top matches:")
                    for m in result["matches"]:
                        st.write(f"- **{m['product_name']}** ({m['master_category']}/{m['sub_category']}) "
                                 f"— {m['similarity']*100:.1f}% similar (id={m['id']})")
                    st.caption(f"Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)

# ---- Tab 5: NER ---- #
with tabs[4]:
    st.subheader("Extract attributes from a description")
    ner_text = st.text_input("Product description", placeholder="e.g. Nike Men Blue Cotton Track Jersey", key="ner_text")
    if st.button("Extract entities"):
        if not ner_text.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("Extracting..."):
                resp = api_post_json("/ner", {"text": ner_text})
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    if result["entities"]:
                        for ent in result["entities"]:
                            st.write(f"**{ent['label']}**: {ent['text']}")
                    else:
                        st.info("No recognized attributes found in this text.")
                    st.caption(f"Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)

# ---- Tab 6: Summarization ---- #
with tabs[5]:
    st.subheader("Summarize a long supplier description")
    summarize_text_input = st.text_area(
        "Long-form text",
        placeholder="Paste a multi-sentence supplier description here...",
        height=150,
    )
    if st.button("Summarize"):
        if not summarize_text_input.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("Summarizing..."):
                resp = api_post_json("/summarize", {"text": summarize_text_input})
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    if result["was_summarized"]:
                        st.success(result["summary"])
                    else:
                        st.info("Input was too short to summarize — returned as-is:")
                        st.write(result["summary"])
                    st.caption(f"Original word count: {result['original_word_count']} | "
                               f"Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)

# ---- Tab 7: Text Generation ---- #
with tabs[6]:
    st.subheader("Generate a catalog description from attributes")
    c1, c2, c3 = st.columns(3)
    with c1:
        gen_brand = st.text_input("Brand", placeholder="Nike")
        gen_color = st.text_input("Color", placeholder="Blue")
        gen_material = st.text_input("Material", placeholder="Cotton")
    with c2:
        gen_article_type = st.text_input("Article type", placeholder="Track Jacket")
        gen_sub_category = st.text_input("Sub-category", placeholder="Topwear")
        gen_gender = st.text_input("Gender", placeholder="Men")
    with c3:
        gen_usage = st.text_input("Usage", placeholder="Sports")
        gen_season = st.text_input("Season", placeholder="Summer")
    gen_extra_context = st.text_area("Extra notes (optional)", placeholder="Machine washable, imported.")

    if st.button("Generate description"):
        payload = {
            "brand": gen_brand or None,
            "color": gen_color or None,
            "material": gen_material or None,
            "article_type": gen_article_type or None,
            "sub_category": gen_sub_category or None,
            "gender": gen_gender or None,
            "usage": gen_usage or None,
            "season": gen_season or None,
            "extra_context": gen_extra_context or None,
        }
        if not any(v for v in payload.values()):
            st.warning("Fill in at least one field.")
        else:
            with st.spinner("Generating..."):
                resp = api_post_json("/generate-description", payload)
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(result["generated_description"])
                    st.caption(f"Backend: {result['backend']} | Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)

# ---- Tab 8: Catalog Q&A ---- #
with tabs[7]:
    st.subheader("Ask a question about the catalog")
    qa_question = st.text_input("Question", placeholder="e.g. What blue running shoes do you have for men?")
    if st.button("Ask"):
        if not qa_question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Searching catalog and generating answer..."):
                resp = api_post_json("/qa", {"question": qa_question, "top_k": 5})
            if resp is not None:
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(result["answer"])
                    with st.expander("Sources used"):
                        for s in result["sources"]:
                            st.write(f"- {s['product_name']} ({s['master_category']}/{s['sub_category']}) "
                                     f"— {s['similarity']*100:.1f}% relevant")
                    st.caption(f"Backend: {result['backend']} | Latency: {result['latency_ms']} ms")
                else:
                    show_error_response(resp)