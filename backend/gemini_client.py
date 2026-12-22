"""Small client for the Google Gemini API (free tier friendly).

Security rules followed here:
- The API key is read from an environment variable, never hard-coded.
- The key is sent in a request header, not in the URL, so it cannot leak
  through logged URLs.
- Error messages never contain the key or any document text.
"""
from __future__ import annotations

import os
from typing import Optional

import httpx

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"

# Tests set this to an httpx.MockTransport so no real network call is made.
_TEST_TRANSPORT: Optional[httpx.AsyncBaseTransport] = None


class GeminiError(Exception):
    """Raised when Gemini cannot give us an answer. `code` is a short label."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def ai_enabled() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


async def generate(system_prompt: str, user_prompt: str) -> str:
    """Send one prompt to Gemini and return the answer text."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiError("not_configured", "GEMINI_API_KEY is not set on the server.")

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    base_url = os.getenv("GEMINI_API_BASE", DEFAULT_BASE_URL).rstrip("/")
    timeout = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
    url = f"{base_url}/v1beta/models/{model}:generateContent"

    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2048},
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=timeout, transport=_TEST_TRANSPORT) as client:
            response = await client.post(url, json=body, headers=headers)
    except httpx.TimeoutException as exc:
        raise GeminiError("timeout", "Gemini took too long to respond.") from exc
    except httpx.HTTPError as exc:
        raise GeminiError("network_error", "Could not reach Gemini.") from exc

    if response.status_code == 429:
        raise GeminiError("rate_limited", "Gemini free-tier limit reached. Try again later.")
    if response.status_code in (401, 403):
        raise GeminiError("auth_error", "Gemini rejected the API key.")
    if response.status_code == 404:
        raise GeminiError("model_not_found", "The Gemini model name was not found.")
    if response.status_code >= 400:
        raise GeminiError("http_error", f"Gemini returned HTTP {response.status_code}.")

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts).strip()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        # Happens when the reply is blocked or empty.
        raise GeminiError("empty_response", "Gemini returned no answer.") from exc

    if not text:
        raise GeminiError("empty_response", "Gemini returned no answer.")
    return text
