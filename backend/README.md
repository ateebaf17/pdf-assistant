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

**Important:** `/search` is retrieval only. The `/chat` endpoint (below) adds a Google Gemini model that writes answers from the retrieved passages. Scanned PDFs need OCR, which is not included. Uploaded files and indexes are held in memory and disappear when the server restarts. This is a development/demo backend, not production storage.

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

## AI chat (Gemini)
`POST /chat` retrieves the best passages (same TF-IDF search as `/search`), sends only those passages plus the last few messages to Google Gemini, and returns a written answer with page references. If Gemini is unavailable (no key, free limit reached, timeout) it returns the closest passage with `"mode": "fallback"` instead of failing.

Request:
```json
{"document_ids": ["paste-id-here"], "question": "What is data mining?",
 "history": [{"role": "user", "text": "earlier question"}, {"role": "assistant", "text": "earlier answer"}]}
```
Response modes: `ai` (written answer), `fallback` (AI unavailable, closest passage, `ai_error` says why), `no_evidence` (nothing relevant found; Gemini is not called).

### Setting up the key (never commit it)
1. Create a free key at https://aistudio.google.com (Get API key).
2. Copy `backend/.env.example` to `backend/.env` and paste your key. `.env` is listed in `.gitignore`, so Git ignores it.
3. Start the API as usual. Check `http://127.0.0.1:8000/health`: `"ai_enabled": true` means the key was found.
4. On Render, add `GEMINI_API_KEY` in the service's Environment settings instead of using a file.

Settings: `GEMINI_MODEL` (model name from AI Studio), `CHAT_RATE_LIMIT_PER_MINUTE` (default 20), `GEMINI_TIMEOUT_SECONDS` (default 30).

Privacy: on the free tier, Google may use prompts to improve its products, so do not upload private documents.
