from io import BytesIO

import fitz
import pytest
from fastapi.testclient import TestClient

from backend.main import DOCUMENTS, app

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_documents():
    DOCUMENTS.clear()
    yield
    DOCUMENTS.clear()


def make_pdf(text: str) -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["stored_documents"] == 0
    assert isinstance(body["ai_enabled"], bool)


def test_upload_and_search_pdf():
    pdf_bytes = make_pdf(
        "Machine learning is a field of artificial intelligence. "
        "It uses data to train computer models and make predictions."
    )
    upload = client.post(
        "/documents",
        files={"file": ("machine-learning.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload.status_code == 200
    payload = upload.json()
    assert payload["pages"] == 1
    assert payload["chunks_indexed"] >= 1

    search = client.post(
        "/search",
        json={"document_id": payload["document_id"], "question": "machine learning models"},
    )
    assert search.status_code == 200
    result = search.json()
    assert result["answer_status"] == "evidence_found"
    assert result["results"][0]["page"] == 1
    assert "Machine learning" in result["results"][0]["text"]


def test_rejects_non_pdf_upload():
    response = client.post(
        "/documents",
        files={"file": ("notes.txt", BytesIO(b"not a pdf"), "text/plain")},
    )
    assert response.status_code == 400


def test_search_returns_404_for_unknown_document():
    response = client.post(
        "/search",
        json={"document_id": "missing", "question": "find something"},
    )
    assert response.status_code == 404


def test_rejects_too_short_question():
    response = client.post(
        "/search",
        json={"document_id": "missing", "question": "x"},
    )
    assert response.status_code == 422
