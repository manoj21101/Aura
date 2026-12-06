"""
TTS Service — local text-to-speech using macOS's built-in `say` command.

Runs fully offline. Originally implemented with pyttsx3, but pyttsx3's
macOS (NSSpeechSynthesizer/pyobjc) driver proved unreliable on this
environment's pyobjc version — even after patching missing imports and
super() calls, synthesized audio was consistently truncated to a fixed
4096-byte buffer, apparently due to broken delegate callbacks. Using the
OS-level `say` binary directly via subprocess avoids pyobjc entirely and
blocks until the file write is genuinely complete.

The interface is deliberately narrow (`synthesize`) so a cloud TTS
provider (e.g. ElevenLabs) can be dropped in later, in Phase 6, without
changing any calling code.
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from config.settings import settings

OUTPUT_DIR = Path("assets/tts_output")


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Normalized output of a text-to-speech call."""

    audio_path: Path
    text: str


class TTSServiceError(RuntimeError):
    """Raised when speech synthesis fails."""


class TTSService:
    """
    Wrapper around macOS's `say` command for local text-to-speech.

    `say` writes AIFF natively; we ask it to write directly, then convert
    to WAV via `afconvert` (also built into macOS) so downstream code and
    the browser <audio> player get a standard WAV file.
    """

    def __init__(self, rate: int | None = None, volume: float | None = None) -> None:
        # `say`'s --rate is words-per-minute; pyttsx3's rate/volume scales
        # don't map 1:1, so keep sane defaults if settings values look like
        # pyttsx3-style numbers.
        self._rate = rate or settings.tts_rate
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, output_path: str | Path | None = None) -> SynthesisResult:
        """
        Convert text to a saved WAV file and return its path.

        If `output_path` is not given, a unique filename is generated under
        `assets/tts_output/`.
        """
        if not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        path = Path(output_path) if output_path else OUTPUT_DIR / f"{uuid.uuid4().hex}.wav"
        aiff_path = path.with_suffix(".aiff")

        try:
            # `say` blocks until the AIFF file is completely written —
            # no async delegate callbacks, no pyobjc involved.
            subprocess.run(
                ["say", "-r", str(self._rate), "-o", str(aiff_path), text],
                check=True,
                capture_output=True,
                text=True,
            )

            # Convert AIFF -> WAV via afconvert (also built into macOS).
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16", str(aiff_path), str(path)],
                check=True,
                capture_output=True,
                text=True,
            )

        except subprocess.CalledProcessError as exc:
            logger.error("TTS synthesis failed: {}", exc.stderr)
            raise TTSServiceError(f"TTS synthesis failed: {exc.stderr}") from exc
        except Exception as exc:
            logger.error("TTS synthesis failed: {}", exc)
            raise TTSServiceError(f"TTS synthesis failed: {exc}") from exc
        finally:
            if aiff_path.exists():
                aiff_path.unlink()

        if not path.exists() or path.stat().st_size <= 44:
            raise TTSServiceError(
                f"TTS produced an empty or truncated file "
                f"({path.stat().st_size if path.exists() else 0} bytes): {path}"
            )

        return SynthesisResult(audio_path=path, text=text)


# Module-level singleton — agents import this directly:
#   from services.tts_service import tts_service
tts_service = TTSService()