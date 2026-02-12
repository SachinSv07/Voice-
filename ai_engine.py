"""AI engine for generating responses using Gemini API."""
from __future__ import annotations

import requests

from config import (
    GROQ_API_KEY,
    GROQ_API_URL,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
    GROQ_MAX_HISTORY_TURNS,
    require_env,
)


_conversation_history: list[dict[str, object]] = []


def generate_response(user_input: str) -> str:
    """Generate a clean text response from the Groq API."""
    if not user_input or not user_input.strip():
        raise ValueError("Input cannot be empty.")

    require_env("GROQ_API_KEY", GROQ_API_KEY)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }

    system_message = (
        "You are a friendly voice assistant. "
        "Respond naturally, with clear and concise sentences, "
        "as if speaking to a person in conversation."
    )

    messages = [
        {"role": "system", "content": system_message},
        *_conversation_history,
        {"role": "user", "content": user_input.strip()},
    ]

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512,
    }

    try:
        response = requests.post(
            f"{GROQ_API_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=GROQ_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error while calling Groq API: {exc}") from exc

    if not response.ok:
        detail = response.text.strip()
        raise RuntimeError(
            f"Groq API request failed with status {response.status_code}: {detail}"
        )

    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Unexpected response format from Groq API.") from exc

    assistant_text = content.strip()

    _conversation_history.append({"role": "user", "content": user_input.strip()})
    _conversation_history.append({"role": "assistant", "content": assistant_text})

    max_items = max(GROQ_MAX_HISTORY_TURNS, 0) * 2
    if max_items and len(_conversation_history) > max_items:
        _conversation_history[:] = _conversation_history[-max_items:]

    return assistant_text
