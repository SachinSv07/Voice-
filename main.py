"""Terminal-based voice assistant entry point."""
from __future__ import annotations

import os
import sys
import threading
import time

from ai_engine import generate_response
from config import (
    GROQ_API_KEY,
    MURF_API_KEY,
    require_env,
)
from tts_engine import play_audio, text_to_speech


class LoadingSpinner:
    """Simple terminal spinner shown during long-running operations."""

    def __init__(self, message: str = "Working") -> None:
        self._message = message
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self) -> None:
        spinner = "|/-\\"
        idx = 0
        while not self._stop_event.is_set():
            print(f"\r{self._message} {spinner[idx % len(spinner)]}", end="", flush=True)
            idx += 1
            time.sleep(0.1)
        print("\r", end="", flush=True)

    def __enter__(self) -> "LoadingSpinner":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_event.set()
        self._thread.join()


def verify_keys() -> None:
    """Validate that required API keys are present."""
    require_env("GROQ_API_KEY", GROQ_API_KEY)
    require_env("MURF_API_KEY", MURF_API_KEY)


def main() -> None:
    """Run the interactive voice assistant loop."""
    try:
        verify_keys()
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    print("Voice assistant ready. Type your message or 'exit' to quit.")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Goodbye!")
            break
        if not user_input:
            print("Please enter some text.")
            continue

        try:
            with LoadingSpinner("Generating response"):
                ai_response = generate_response(user_input)
            print(f"AI: {ai_response}")

            with LoadingSpinner("Generating speech"):
                audio_path = text_to_speech(ai_response)
            if audio_path:
                try:
                    play_audio(audio_path)
                finally:
                    if os.path.exists(audio_path):
                        try:
                            os.remove(audio_path)
                        except OSError:
                            pass
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
