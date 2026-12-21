# Local PDF Assistant — Python API

This backend adds genuine Python-based PDF processing and machine-learning retrieval to the existing browser app.

## What it currently does
- Extracts selectable text from uploaded PDFs with PyMuPDF.
- Splits text into overlapping, page-aware chunks.
- Builds a TF-IDF index with scikit-learn.
- Ranks passages for a question using cosine similarity.
- Returns matching passages with PDF page numbers.
- Validates PDF file signatures and rejects empty, oversized, unreadable, or non-searchable uploads.
- Keeps at most 10 indexed documents in memory so the demo process has a bounded document cache.
- Includes automated API tests for health checks, uploads, retrieval, and validation.

**Important:** This is an ML-powered retrieval API, not a generative chatbot. It does not call an LLM or invent answers. Scanned PDFs need OCR, which is not included. Uploaded files and indexes are held in memory and disappear when the server restarts. This is a development/demo backend, not production storage.

## Run locally (Windows PowerShell)

1. Install Python 3.11 or newer.
2. Open PowerShell in the repository folder.
3. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
pip install -r backend/requirements.txt
```

5. Start the API from the repository root:

```powershell
uvicorn backend.main:app --reload
```

6. Open the interactive API page at http://127.0.0.1:8000/docs.
7. Run the backend tests from the repository root:

```powershell
py -m pytest backend -q
```

## API flow
1. `POST /documents` — choose a PDF using the `file` field. Save the returned `document_id`.
2. `POST /search` — send JSON such as:

```json
{
  "document_id": "paste-id-here",
  "question": "What does the document say about the main topic?",
  "top_k": 5
}
```

3. Check the returned passage text and page number.

## Hosting note
GitHub Pages hosts static files only; it does not run this Python API. Deploy the backend to a Python-capable host before connecting it to the public website. CORS is allowlisted by default for the published GitHub Pages origin and common local development origins. Set `CORS_ORIGINS` to a comma-separated list of exact origins when deploying elsewhere. Replace in-memory storage with persistent, access-controlled storage before production.
