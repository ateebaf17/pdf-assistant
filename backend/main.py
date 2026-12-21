from __future__ import annotations

import hashlib
import os
import re
from typing import Dict, List

import fitz
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(
    title="Local PDF Assistant API",
    description="PDF text extraction and ML-based semantic-style retrieval using TF-IDF cosine similarity.",
    version="1.0.0",
)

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
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# In-memory demo store. Documents are cleared whenever the API process restarts.
DOCUMENTS: Dict[str, dict] = {}
MAX_STORED_DOCUMENTS = 10
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class SearchRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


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


@app.get("/")
def root():
    return {"message": "Local PDF Assistant API is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "stored_documents": len(DOCUMENTS)}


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
    DOCUMENTS.pop(document_id, None)
    while len(DOCUMENTS) >= MAX_STORED_DOCUMENTS:
        DOCUMENTS.pop(next(iter(DOCUMENTS)))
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

    query_vector = document["vectorizer"].transform([request.question])
    scores = cosine_similarity(query_vector, document["matrix"]).ravel()
    best_indices = np.argsort(scores)[::-1][: request.top_k]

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

    return {
        "question": request.question,
        "results": results,
        "answer_status": "evidence_found" if results else "no_matching_text",
        "note": "These are retrieved PDF passages, not an AI-generated answer. Check the cited page before relying on them.",
    }


@app.get("/documents")
def list_documents():
    return [
        {"document_id": key, "filename": value["name"], "pages": value["pages"], "chunks_indexed": len(value["chunks"])}
        for key, value in DOCUMENTS.items()
    ]
