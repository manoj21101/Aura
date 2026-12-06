"""
Centralized configuration for AURA.

All environment-driven values are loaded and validated here ONCE, using
pydantic-settings. Every other module imports `settings` from this file
instead of calling `os.getenv` directly — this keeps config access
type-safe and gives us a single source of truth.
"""

from functools import lru_cache

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class SettingsError(RuntimeError):
    """Raised when .env is missing a required value or has an invalid one."""


class Settings(BaseSettings):
    """Strongly-typed application settings, populated from `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM provider (any OpenAI-compatible API) ---
    genai_base_url: str = "https://openrouter.ai/api/v1"
    genai_api_key: str = Field(min_length=1)
    # Keep this on. Turning it off removes protection against interception.
    genai_ssl_verify: bool = True

    # --- LLM (single reasoning/response model — per architecture constraint) ---
    # Required. One model, or several separated by commas as fallbacks.
    llm_model: str = Field(min_length=1)
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.4

    # --- Whisper (speech-to-text) ---
    # "gateway" uses a Whisper model hosted by the LLM provider above.
    # "local" uses faster-whisper running on this machine.
    # "google_free" uses SpeechRecognition's free Google Web Speech API.
    whisper_provider: str = "gateway"
    whisper_model: str = "whisper-1"
    whisper_local_model_size: str = "base"
    whisper_local_device: str = "cpu"
    whisper_local_compute_type: str = "int8"

    # --- TTS ---
    tts_rate: int = 175
    tts_volume: float = 1.0

    # --- App ---
    app_env: str = "development"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """
    Return a cached Settings instance.

    Using lru_cache means the .env file is parsed once per process, and every
    module gets the exact same Settings object rather than re-reading disk.
    """
    try:
        return Settings()
    except ValidationError as exc:
        # List only the setting names. Pydantic's own message includes the
        # input values, which could print the API key.
        names = ", ".join(sorted({str(e["loc"][0]).upper() for e in exc.errors()}))
        message = f"Missing or invalid settings: {names}. Add them to .env (see .env.example)."
    raise SettingsError(message)


# Convenience import: `from config.settings import settings`
settings = get_settings()