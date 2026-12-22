"""Tests for the AI chat endpoint. A fake Gemini is used, so no real API key is needed."""
import json
from io import BytesIO

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient

from backend import gemini_client
from backend.main import DOCUMENTS, app, rate_limiter

client = TestClient(app)
FAKE_KEY = "test-key-NOT-REAL-12345"


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    DOCUMENTS.clear()
    rate_limiter.reset()
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GEMINI_MODEL", "fake-model")
    monkeypatch.setattr(gemini_client, "_TEST_TRANSPORT", None)
    yield
    DOCUMENTS.clear()
    rate_limiter.reset()


def make_pdf(*pages: str) -> bytes:
    pdf = fitz.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def upload(*pages: str, name: str = "notes.pdf") -> str:
    response = client.post("/documents", files={"file": (name, BytesIO(make_pdf(*pages)), "application/pdf")})
    assert response.status_code == 200
    return response.json()["document_id"]


def fake_gemini(monkeypatch, status=200, answer="Data mining finds patterns in data (p. 1).", raw=None):
    """Replace the network with a fake Gemini. Returns the list of requests it received."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "nope"}})
        body = raw if raw is not None else {"candidates": [{"content": {"parts": [{"text": answer}]}}]}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(gemini_client, "_TEST_TRANSPORT", httpx.MockTransport(handler))
    return seen


DM_PAGES = (
    "Data mining is the process of discovering patterns in large data sets. It combines statistics and machine learning.",
    "Clustering groups similar records together. Classification assigns records to known categories.",
)


def ask(document_id, question, history=None, **extra):
    payload = {"document_ids": [document_id], "question": question, "history": history or [], **extra}
    return client.post("/chat", json=payload)


def test_health_reports_ai_enabled(monkeypatch):
    assert client.get("/health").json()["ai_enabled"] is True
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert client.get("/health").json()["ai_enabled"] is False


def test_ai_answer_with_page_reference(monkeypatch):
    seen = fake_gemini(monkeypatch)
    doc_id = upload(*DM_PAGES)
    response = ask(doc_id, "What is data mining?")
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "ai"
    assert data["answer"] == "Data mining finds patterns in data (p. 1)."
    assert data["cited_pages"] == [1]
    assert data["sources"][0]["page"] == 1

    # The request sent to Gemini: key in header only, excerpts and question in the prompt
    assert len(seen) == 1
    sent = seen[0]
    assert sent.headers["x-goog-api-key"] == FAKE_KEY
    assert FAKE_KEY not in str(sent.url)
    assert "fake-model" in str(sent.url)
    body = json.loads(sent.content)
    prompt = body["contents"][0]["parts"][0]["text"]
    assert "Data mining is the process" in prompt
    assert "[Page 1]" in prompt
    assert "What is data mining?" in prompt
    assert "ONLY the document excerpts" in body["system_instruction"]["parts"][0]["text"]


def test_follow_up_uses_history(monkeypatch):
    seen = fake_gemini(monkeypatch)
    doc_id = upload(*DM_PAGES)
    history = [
        {"role": "user", "text": "What is data mining?"},
        {"role": "assistant", "text": "It finds patterns in large data sets (p. 1)."},
    ]
    response = ask(doc_id, "explain it simply", history)
    data = response.json()
    assert data["mode"] == "ai"  # retrieval worked even though the follow-up has no topic words
    prompt = json.loads(seen[0].content)["contents"][0]["parts"][0]["text"]
    assert "CONVERSATION SO FAR" in prompt
    assert "User: What is data mining?" in prompt
    assert "Assistant: It finds patterns" in prompt
    assert prompt.rstrip().endswith("explain it simply")


def test_invented_page_numbers_are_ignored(monkeypatch):
    fake_gemini(monkeypatch, answer="Clustering groups records (p. 2) and more (p. 99).")
    doc_id = upload(*DM_PAGES)
    data = ask(doc_id, "What is clustering?").json()
    assert data["mode"] == "ai"
    assert data["cited_pages"] == [2]


def test_multiple_documents_are_labelled(monkeypatch):
    seen = fake_gemini(monkeypatch)
    first = upload(*DM_PAGES, name="mining.pdf")
    second = upload("Photosynthesis converts light energy into chemical energy in plants.", name="biology.pdf")
    response = client.post("/chat", json={"document_ids": [first, second], "question": "What is data mining?"})
    assert response.status_code == 200
    assert "File: mining.pdf | Page 1" in json.loads(seen[0].content)["contents"][0]["parts"][0]["text"]


def test_no_matching_text_does_not_call_gemini(monkeypatch):
    seen = fake_gemini(monkeypatch)
    doc_id = upload(*DM_PAGES)
    data = ask(doc_id, "zebra giraffe elephant").json()
    assert data["mode"] == "no_evidence"
    assert data["sources"] == []
    assert seen == []


@pytest.mark.parametrize(
    "status, expected_code",
    [(429, "rate_limited"), (403, "auth_error"), (404, "model_not_found"), (500, "http_error")],
)
def test_falls_back_when_gemini_fails(monkeypatch, status, expected_code):
    fake_gemini(monkeypatch, status=status)
    doc_id = upload(*DM_PAGES)
    response = ask(doc_id, "What is data mining?")
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "fallback"
    assert data["ai_error"] == expected_code
    assert "Data mining is the process" in data["answer"]
    assert "(p. 1)" in data["answer"]
    assert data["sources"][0]["page"] == 1
    assert FAKE_KEY not in response.text


def test_falls_back_without_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    doc_id = upload(*DM_PAGES)
    data = ask(doc_id, "What is data mining?").json()
    assert data["mode"] == "fallback"
    assert data["ai_error"] == "not_configured"


def test_falls_back_on_empty_or_blocked_reply(monkeypatch):
    fake_gemini(monkeypatch, raw={"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}})
    doc_id = upload(*DM_PAGES)
    data = ask(doc_id, "What is data mining?").json()
    assert data["mode"] == "fallback"
    assert data["ai_error"] == "empty_response"


def test_falls_back_on_timeout(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("too slow", request=request)

    monkeypatch.setattr(gemini_client, "_TEST_TRANSPORT", httpx.MockTransport(handler))
    doc_id = upload(*DM_PAGES)
    data = ask(doc_id, "What is data mining?").json()
    assert data["mode"] == "fallback"
    assert data["ai_error"] == "timeout"


def test_unknown_document_returns_404(monkeypatch):
    fake_gemini(monkeypatch)
    assert ask("missing", "What is data mining?").status_code == 404


def test_request_validation(monkeypatch):
    doc_id = upload(*DM_PAGES)
    assert ask(doc_id, "x").status_code == 422
    assert ask(doc_id, "What is data mining?", [{"role": "system", "text": "hi"}]).status_code == 422
    assert client.post("/chat", json={"document_ids": [], "question": "What is it?"}).status_code == 422


def test_rate_limit_protects_free_quota(monkeypatch):
    fake_gemini(monkeypatch)
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "2")
    doc_id = upload(*DM_PAGES)
    assert ask(doc_id, "What is data mining?").status_code == 200
    assert ask(doc_id, "What is clustering?").status_code == 200
    assert ask(doc_id, "What is classification?").status_code == 429


def test_search_endpoint_still_works():
    doc_id = upload(*DM_PAGES)
    data = client.post("/search", json={"document_id": doc_id, "question": "clustering records"}).json()
    assert data["answer_status"] == "evidence_found"
    assert data["results"][0]["page"] == 2
