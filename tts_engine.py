"""Text-to-speech engine using Murf API."""
from __future__ import annotations

import atexit
import tempfile
import time
import requests

from murf import Murf
import pygame

from config import (
    MURF_API_KEY,
    MURF_VOICE_ID,
    MURF_STYLE,
    MURF_MODEL,
    MURF_TIMEOUT_SECONDS,
    TTS_PROVIDER,
    require_env,
)

_MURF_CLIENT: Murf | None = None
_REQUESTS_SESSION: requests.Session | None = None
_PYGAME_INITIALIZED = False


def _get_murf_client() -> Murf:
    global _MURF_CLIENT
    if _MURF_CLIENT is None:
        _MURF_CLIENT = Murf(api_key=MURF_API_KEY)
    return _MURF_CLIENT


def _get_requests_session() -> requests.Session:
    global _REQUESTS_SESSION
    if _REQUESTS_SESSION is None:
        _REQUESTS_SESSION = requests.Session()
    return _REQUESTS_SESSION


def _init_pygame() -> None:
    global _PYGAME_INITIALIZED
    if _PYGAME_INITIALIZED:
        return
    pygame.mixer.init()
    _PYGAME_INITIALIZED = True


def _shutdown_pygame() -> None:
    global _PYGAME_INITIALIZED
    if not _PYGAME_INITIALIZED:
        return
    try:
        pygame.mixer.music.stop()
        pygame.mixer.quit()
    except pygame.error:
        pass
    _PYGAME_INITIALIZED = False


atexit.register(_shutdown_pygame)


def _local_text_to_speech(text: str) -> None:
    """Speak text using local TTS (pyttsx3)."""
    try:
        import pyttsx3
    except ImportError as exc:
        raise RuntimeError(
            "Local TTS requires pyttsx3. Install it or set TTS_PROVIDER=murf."
        ) from exc

    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


def text_to_speech(text: str) -> str | None:
    """Convert text to speech using Murf API and save as temp file, or use local TTS."""
    if not text or not text.strip():
        raise ValueError("Text for speech synthesis cannot be empty.")

    if TTS_PROVIDER == "local":
        _local_text_to_speech(text.strip())
        return None

    require_env("MURF_API_KEY", MURF_API_KEY)

    client = _get_murf_client()
    try:
        request_kwargs = {
            "voice_id": MURF_VOICE_ID,
            "text": text.strip(),
            "multi_native_locale": "en-US",
        }
        if MURF_STYLE:
            request_kwargs["style"] = MURF_STYLE

        try:
            if MURF_MODEL:
                response = client.text_to_speech.generate(
                    **{**request_kwargs, "model": MURF_MODEL}
                )
            else:
                response = client.text_to_speech.generate(**request_kwargs)
        except TypeError as exc:
            if "unexpected keyword argument 'model'" in str(exc):
                response = client.text_to_speech.generate(**request_kwargs)
            else:
                raise
    except Exception as exc:
        raise RuntimeError(f"Murf SDK error while generating speech: {exc}") from exc

    audio_file = getattr(response, "audio_file", None)
    if not audio_file and isinstance(response, dict):
        audio_file = response.get("audio_file") or response.get("audioFile")
    if not audio_file:
        raise RuntimeError("No audio_file in Murf response.")

    try:
        session = _get_requests_session()
        audio_response = session.get(
            audio_file,
            timeout=MURF_TIMEOUT_SECONDS,
            headers={"Accept": "audio/mpeg,audio/*;q=0.9,*/*;q=0.1"},
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error while fetching Murf audio file: {exc}") from exc

    if not audio_response.ok:
        detail = audio_response.text.strip()
        raise RuntimeError(
            "Failed to download Murf audio file "
            f"(status {audio_response.status_code}): {detail}"
        )

    content = audio_response.content
    if not content:
        raise RuntimeError("Downloaded Murf audio file is empty.")

    content_type = (audio_response.headers.get("Content-Type") or "").lower()
    looks_like_mp3 = content.startswith(b"ID3") or (
        len(content) > 1 and content[0] == 0xFF and content[1] in (0xFB, 0xF3, 0xF2)
    )
    looks_like_wav = content.startswith(b"RIFF") and b"WAVE" in content[:32]
    looks_like_ogg = content.startswith(b"OggS")

    if ("audio" not in content_type) and not (looks_like_mp3 or looks_like_wav or looks_like_ogg):
        snippet = content[:300].decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            "Downloaded Murf audio file is not valid MP3 content. "
            f"Content-Type: {content_type or 'unknown'}. "
            f"Response snippet: {snippet}"
        )

    suffix = ".mp3"
    if "wav" in content_type or looks_like_wav:
        suffix = ".wav"
    elif "ogg" in content_type or looks_like_ogg:
        suffix = ".ogg"
    elif "mpeg" in content_type or looks_like_mp3:
        suffix = ".mp3"

    # Write to temp audio file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(content)
        return tmp_file.name


def play_audio(file_path: str) -> None:
    """Play an audio file reliably on Windows using pygame."""
    if not file_path:
        raise ValueError("Audio file path cannot be empty.")

    try:
        _init_pygame()
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
    except pygame.error as exc:
        raise RuntimeError(f"Audio playback failed: {exc}") from exc
    finally:
        try:
            pygame.mixer.music.stop()
        except pygame.error:
            pass
