"""AI engine for generating responses using Gemini API."""
from __future__ import annotations

import requests

from config import (
    GEMINI_API_KEY,
    GEMINI_API_URL,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SECONDS,
    require_env,
)


def generate_response(user_input: str) -> str:
    """Generate a clean text response from the Gemini API."""
    if not user_input or not user_input.strip():
        raise ValueError("Input cannot be empty.")

    require_env("GEMINI_API_KEY", GEMINI_API_KEY)

    headers = {"Content-Type": "application/json"}
    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are a friendly voice assistant. "
                        "Respond naturally, with clear and concise sentences, "
                        "as if speaking to a person in conversation."
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_input.strip()}],
            }
        ],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 512},
    }

    try:
        response = requests.post(
            f"{GEMINI_API_URL}/{GEMINI_MODEL}:generateContent",
            headers=headers,
            params={"key": GEMINI_API_KEY},
            json=payload,
            timeout=GEMINI_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error while calling Gemini API: {exc}") from exc

    if not response.ok:
        detail = response.text.strip()
        raise RuntimeError(
            f"Gemini API request failed with status {response.status_code}: {detail}"
        )

    data = response.json()
    try:
        content = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Unexpected response format from Gemini API.") from exc

    return content.strip()
