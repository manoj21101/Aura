"""
Whisper Service — speech-to-text, with three interchangeable backends:

  "gateway"    — a Whisper model hosted by the LLM provider (set
                 WHISPER_MODEL to its name), via the OpenAI-compatible
                 audio-transcriptions API. No local model download, but
                 depends on that specific deployment being up.

  "local"      — faster-whisper running on this machine. Fallback for when
                 the gateway's Whisper deployment is unavailable (as it was
                 during initial hackathon testing — it hung with no
                 response rather than erroring cleanly). Requires a one-time
                 model download (~150MB for the "base" size).

  "google_free" — Google's free public speech recognition API via the
                 `SpeechRecognition` package. No model download, no gateway
                 dependency — just needs internet access. Good middle
                 ground when you want something working immediately
                 without waiting on gateway fixes or a local model pull.

Switch between them with WHISPER_PROVIDER in .env. Every agent depends on
the module-level `whisper_service` singleton and the shared
`TranscriptionResult` shape — nothing downstream needs to know which
backend is active.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
from loguru import logger

from config.settings import settings


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Normalized transcription output, shared by both backends."""

    text: str


class WhisperServiceError(RuntimeError):
    """Raised when transcription fails or the input audio is invalid."""


class _WhisperBackend(Protocol):
    def transcribe(self, path: Path) -> TranscriptionResult: ...


class _GatewayWhisperBackend:
    """Speech-to-text via the LLM provider's hosted Whisper model."""

    def __init__(self, model: str, api_key: str, base_url: str) -> None:
        from openai import OpenAI  # local import: only needed for this backend

        http_client = httpx.Client(verify=settings.genai_ssl_verify, timeout=60.0)
        self._model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, http_client=http_client, timeout=60.0)

    def transcribe(self, path: Path) -> TranscriptionResult:
        try:
            with path.open("rb") as audio_file:
                result = self._client.audio.transcriptions.create(
                    model=self._model,
                    file=audio_file,
                )
        except Exception as exc:
            raise WhisperServiceError(f"Gateway transcription failed: {exc}") from exc

        return TranscriptionResult(text=result.text.strip())


class _LocalWhisperBackend:
    """Speech-to-text via faster-whisper, running fully on this machine."""

    def __init__(self, model_size: str, device: str, compute_type: str) -> None:
        from faster_whisper import WhisperModel  # local import: only needed for this backend

        logger.info("Loading local Whisper model '{}' on {} ({})", model_size, device, compute_type)
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, path: Path) -> TranscriptionResult:
        try:
            segments, _info = self._model.transcribe(str(path))
            text = " ".join(segment.text.strip() for segment in segments)
        except Exception as exc:
            raise WhisperServiceError(f"Local transcription failed: {exc}") from exc

        return TranscriptionResult(text=text.strip())


class _GoogleFreeSTTBackend:
    """
    Speech-to-text via SpeechRecognition's free Google Web Speech API.

    Reads the same on-disk WAV file the other backends do (via
    `sr.AudioFile`), so it fits the shared interface without needing live
    microphone access here — recording stays the caller's job either way.
    """

    def __init__(self) -> None:
        import speech_recognition as sr  # local import: only needed for this backend

        self._sr = sr
        self._recognizer = sr.Recognizer()

    def transcribe(self, path: Path) -> TranscriptionResult:
        try:
            with self._sr.AudioFile(str(path)) as source:
                audio_data = self._recognizer.record(source)
            text = self._recognizer.recognize_google(audio_data)
        except self._sr.UnknownValueError as exc:
            raise WhisperServiceError("Could not understand the audio.") from exc
        except self._sr.RequestError as exc:
            raise WhisperServiceError(f"Google speech recognition service unavailable: {exc}") from exc
        except Exception as exc:
            raise WhisperServiceError(f"Google STT transcription failed: {exc}") from exc

        return TranscriptionResult(text=text.strip())


class WhisperService:
    """
    Public entry point agents call. Picks a backend once at construction
    time based on `settings.whisper_provider`, then delegates every call.
    """

    def __init__(self, provider: str | None = None) -> None:
        self._provider = provider or settings.whisper_provider
        self._backend: _WhisperBackend = self._build_backend()

    def _build_backend(self) -> _WhisperBackend:
        if self._provider == "gateway":
            return _GatewayWhisperBackend(
                model=settings.whisper_model,
                api_key=settings.genai_api_key,
                base_url=settings.genai_base_url,
            )
        if self._provider == "local":
            return _LocalWhisperBackend(
                model_size=settings.whisper_local_model_size,
                device=settings.whisper_local_device,
                compute_type=settings.whisper_local_compute_type,
            )
        if self._provider == "google_free":
            return _GoogleFreeSTTBackend()
        raise WhisperServiceError(
            f"Unknown WHISPER_PROVIDER '{self._provider}' — expected 'gateway', 'local', or 'google_free'."
        )

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        """Transcribe an audio file to text using the configured backend."""
        path = Path(audio_path)
        if not path.exists():
            raise WhisperServiceError(f"Audio file not found: {path}")

        try:
            return self._backend.transcribe(path)
        except WhisperServiceError:
            raise
        except Exception as exc:
            logger.error("Transcription failed for {}: {}", path, exc)
            raise WhisperServiceError(f"Transcription failed: {exc}") from exc


# Module-level singleton — agents import this directly:
#   from services.whisper_service import whisper_service
whisper_service = WhisperService()