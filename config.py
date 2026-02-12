"""Configuration and environment loading."""
from __future__ import annotations

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Required API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
MURF_API_KEY = os.getenv("MURF_API_KEY", "").strip()

# Groq settings
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
GROQ_API_URL = "https://api.groq.com/openai/v1"
GROQ_TIMEOUT_SECONDS = 60
GROQ_MAX_HISTORY_TURNS = 8  # Number of recent user+model turns to retain

# Murf API settings
MURF_VOICE_ID = "en-US-natalie"  # Default voice (male, friendly)
MURF_STYLE = os.getenv("MURF_STYLE", "").strip()  # Example: Furious
MURF_MODEL = "FALCON"  # Options: GEN2 (high quality) or FALCON (low latency)
MURF_TIMEOUT_SECONDS = 60

# TTS provider: murf (cloud) or local (offline, faster)
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "murf").strip().lower()


def require_env(var_name: str, value: str) -> None:
    """Raise a clear error if a required environment variable is missing."""
    if not value:
        raise ValueError(f"Missing required environment variable: {var_name}")
