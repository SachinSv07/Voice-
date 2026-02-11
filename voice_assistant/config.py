"""Configuration and environment loading."""
from __future__ import annotations

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Required API keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()

# Gemini settings
GEMINI_MODEL = "gemini-flash-latest"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_TIMEOUT_SECONDS = 60

# ElevenLabs settings
ELEVENLABS_API_URL = "https://api.elevenlabs.io/v1/text-to-speech"
ELEVENLABS_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Default voice (Rachel)
ELEVENLABS_MODEL_ID = "eleven_turbo_v2_5"
ELEVENLABS_TIMEOUT_SECONDS = 60


def require_env(var_name: str, value: str) -> None:
    """Raise a clear error if a required environment variable is missing."""
    if not value:
        raise ValueError(f"Missing required environment variable: {var_name}")
