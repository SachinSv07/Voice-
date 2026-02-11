"""Text-to-speech engine using ElevenLabs API."""
from __future__ import annotations

import tempfile
import requests

from config import (
    ELEVENLABS_API_KEY,
    ELEVENLABS_API_URL,
    ELEVENLABS_MODEL_ID,
    ELEVENLABS_TIMEOUT_SECONDS,
    ELEVENLABS_VOICE_ID,
    require_env,
)


def text_to_speech(text: str) -> str:
    """Convert text to speech, save as output.mp3, and return file path."""
    if not text or not text.strip():
        raise ValueError("Text for speech synthesis cannot be empty.")

    require_env("ELEVENLABS_API_KEY", ELEVENLABS_API_KEY)

    url = f"{ELEVENLABS_API_URL}/{ELEVENLABS_VOICE_ID}"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
    }
    payload = {
        "text": text.strip(),
        "model_id": ELEVENLABS_MODEL_ID,
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=ELEVENLABS_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error while calling ElevenLabs API: {exc}") from exc

    if not response.ok:
        detail = response.text.strip()
        raise RuntimeError(
            f"ElevenLabs API request failed with status {response.status_code}: {detail}"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
        tmp_file.write(response.content)
        return tmp_file.name
