from __future__ import annotations

import hashlib
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Literal

import fitz
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import gemini_client
from .chat_service import (
    SYSTEM_PROMPT,
    RateLimiter,
    best_sentence,
    build_user_prompt,
    cited_pages,
    retrieval_query,
    trim_history,
)

# Reads backend/.env on your own computer. On Render the values come from its dashboard.
load_dotenv(Path(__file__).with_name(".env"))

app = FastAPI(
    title="Local PDF Assistant API",
    description="PDF text extraction and ML-based semantic-style retrieval using TF-IDF cosine similarity.",
    version="1.1.0",
)

@app.middleware("http")
async def prevent_private_api_response_caching(request: Request, call_next):
    """Avoid storing private PDF/chat responses in shared browser or proxy caches."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "https://ateebaf17.github.io,http://localhost:5500,http://127.0.0.1:5500",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# In-memory demo store. Documents are cleared whenever the API process restarts.
DOCUMENTS: Dict[str, dict] = {}
# Bounded API retrieval cache: repeated questions reuse TF-IDF results instead of recomputing them.
RETRIEVAL_CACHE: OrderedDict = OrderedDict()
MAX_RETRIEVAL_CACHE = 128
# Per-chat rolling context cache. Each conversation ID is isolated and LRU-bounded.
CONVERSATION_CONTEXT: OrderedDict = OrderedDict()
MAX_CONTEXT_SESSIONS = 100
MAX_STORED_DOCUMENTS = 10
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class SearchRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    document_ids: List[str] = Field(min_length=1, max_length=5)
    question: str = Field(min_length=2, max_length=1000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=20)
    conversation_id: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=5, ge=1, le=8)


rate_limiter = RateLimiter()


def split_into_chunks(text: str, page_number: int, chunk_size: int = 900) -> List[dict]:
    """Create overlapping, page-aware text chunks without splitting every sentence."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 > chunk_size and current:
            chunks.append({"text": current.strip(), "page": page_number})
            overlap = current[-160:]
            current = overlap + " " + sentence
        else:
            current = (current + " " + sentence).strip()
    if current.strip():
        chunks.append({"text": current.strip(), "page": page_number})
    return chunks


def retrieve_cached(document_id: str, document: dict, query: str, top_k: int) -> List[dict]:
    """Return cached passage matches when the same document/query is requested again."""
    key = (document_id, query.casefold().strip(), top_k)
    cached = RETRIEVAL_CACHE.get(key)
    if cached is not None:
        RETRIEVAL_CACHE.move_to_end(key)
        return [dict(hit) for hit in cached]
    results = retrieve(document, query, top_k)
    RETRIEVAL_CACHE[key] = [dict(hit) for hit in results]
    RETRIEVAL_CACHE.move_to_end(key)
    while len(RETRIEVAL_CACHE) > MAX_RETRIEVAL_CACHE:
        RETRIEVAL_CACHE.popitem(last=False)
    return results


def retrieve(document: dict, query: str, top_k: int) -> List[dict]:
    """Return the best-matching passages of one document (TF-IDF cosine similarity)."""
    query_vector = document["vectorizer"].transform([query])
    scores = cosine_similarity(query_vector, document["matrix"]).ravel()
    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for index in best_indices:
        score = float(scores[index])
        if score <= 0:
            continue
        chunk = document["chunks"][int(index)]
        results.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "relevance": round(score, 4),
            "filename": document["name"],
        })
    return results


@app.get("/")
def root():
    return {"message": "Local PDF Assistant API is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "stored_documents": len(DOCUMENTS), "ai_enabled": gemini_client.ai_enabled()}


@app.post("/documents")
async def upload_pdf(file: UploadFile = File(...)):
    if file.content_type not in {"application/pdf", "application/octet-stream"} and not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be 20 MB or smaller.")

    if not raw.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The file does not have a valid PDF signature.")

    try:
        pdf = fitz.open(stream=raw, filetype="pdf")
        pages = []
        chunks = []
        for page_index, page in enumerate(pdf):
            page_text = page.get_text("text")
            pages.append(page_text)
            chunks.extend(split_into_chunks(page_text, page_index + 1))
        pdf.close()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read this PDF. It may be damaged or password-protected.") from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No selectable text found. Scanned PDFs need OCR, which is not enabled yet.")

    document_id = hashlib.sha256(raw).hexdigest()[:16]
    texts = [item["text"] for item in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="The PDF contains text, but not enough searchable words to build an index.") from exc

    # Keep the demo API memory-bounded. Re-uploading the same PDF replaces its entry.
    # CACHE INVALIDATE: a re-upload or document eviction changes the indexed content.
    DOCUMENTS.pop(document_id, None)
    for key in list(RETRIEVAL_CACHE):
        if key[0] == document_id:
            RETRIEVAL_CACHE.pop(key, None)
    while len(DOCUMENTS) >= MAX_STORED_DOCUMENTS:
        evicted_id = next(iter(DOCUMENTS))
        DOCUMENTS.pop(evicted_id)
        for key in list(RETRIEVAL_CACHE):
            if key[0] == evicted_id:
                RETRIEVAL_CACHE.pop(key, None)
    DOCUMENTS[document_id] = {
        "name": file.filename or "uploaded.pdf",
        "pages": len(pages),
        "chunks": chunks,
        "vectorizer": vectorizer,
        "matrix": matrix,
    }
    return {
        "document_id": document_id,
        "filename": file.filename,
        "pages": len(pages),
        "chunks_indexed": len(chunks),
        "message": "PDF text extracted and TF-IDF index created.",
    }


@app.post("/search")
def search_pdf(request: SearchRequest):
    document = DOCUMENTS.get(request.document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found. Upload the PDF again after restarting the API.")

    results = retrieve_cached(request.document_id, document, request.question, request.top_k)

    return {
        "question": request.question,
        "results": results,
        "answer_status": "evidence_found" if results else "no_matching_text",
        "note": "These are retrieved PDF passages, not an AI-generated answer. Check the cited page before relying on them.",
    }


def remember_context(conversation_id: str | None, history: List[dict], question: str, answer: str) -> None:
    """CACHE WRITE: retain a short rolling context for this conversation only."""
    if not conversation_id:
        return
    recent = trim_history(history + [{"role": "user", "text": question}, {"role": "assistant", "text": answer}])
    CONVERSATION_CONTEXT[conversation_id] = recent
    CONVERSATION_CONTEXT.move_to_end(conversation_id)
    while len(CONVERSATION_CONTEXT) > MAX_CONTEXT_SESSIONS:
        CONVERSATION_CONTEXT.popitem(last=False)


@app.delete("/sessions/{conversation_id}")
def clear_conversation_context(conversation_id: str):
    """CACHE INVALIDATE: discard the server-side context when a chat is deleted."""
    CONVERSATION_CONTEXT.pop(conversation_id, None)
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest, http_request: Request):
    """Answer a question from the PDF(s) using Gemini; fall back to plain retrieval if needed."""
    client_id = http_request.client.host if http_request.client else "unknown"
    if not rate_limiter.allow(client_id):
        raise HTTPException(status_code=429, detail="Too many questions too quickly. Please wait a minute and try again.")

    documents = []
    for document_id in dict.fromkeys(request.document_ids):
        document = DOCUMENTS.get(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found. Upload the PDF again after restarting the API.")
        documents.append(document)

    supplied_history = [message.model_dump() for message in request.history]
    # CACHE READ: use this thread's recent context only when the client has no local history to send.
    if request.conversation_id and not supplied_history:
        supplied_history = CONVERSATION_CONTEXT.get(request.conversation_id, [])
    history = trim_history(supplied_history)
    if request.conversation_id and request.conversation_id in CONVERSATION_CONTEXT:
        CONVERSATION_CONTEXT.move_to_end(request.conversation_id)
    query = retrieval_query(request.question, history)

    hits: List[dict] = []
    for document in documents:
        hits.extend(retrieve_cached(document_id, document, query, request.top_k))
    hits.sort(key=lambda hit: hit["relevance"], reverse=True)
    hits = hits[: request.top_k]

    if not hits:
        answer = "I couldn't find anything about that in the selected documents. Try different keywords."
        remember_context(request.conversation_id, history, request.question, answer)
        return {
            "mode": "no_evidence",
            "answer": answer,
            "cited_pages": [],
            "sources": [],
        }

    prompt = build_user_prompt(request.question, history, hits, multi_doc=len(documents) > 1)
    try:
        answer = await gemini_client.generate(SYSTEM_PROMPT, prompt)
    except gemini_client.GeminiError as error:
        top = hits[0]
        fallback_answer = f"{best_sentence(query, top['text'])} (p. {top['page']})"
        remember_context(request.conversation_id, history, request.question, fallback_answer)
        return {
            "mode": "fallback",
            "answer": fallback_answer,
            "ai_error": error.code,
            "cited_pages": [top["page"]],
            "sources": hits,
            "note": "The AI model is unavailable, so this is the closest passage from your PDF, not a written answer.",
        }

    remember_context(request.conversation_id, history, request.question, answer)
    return {"mode": "ai", "answer": answer, "cited_pages": cited_pages(answer, hits), "sources": hits}


@app.get("/documents")
def list_documents():
    return [
        {"document_id": key, "filename": value["name"], "pages": value["pages"], "chunks_indexed": len(value["chunks"])}
        for key, value in DOCUMENTS.items()
    ]
