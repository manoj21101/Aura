"""
Phase 1 smoke test.

Not a formal pytest suite (that comes later) — this is a quick, readable
script to confirm all three Phase 1 services actually work end-to-end
before building anything on top of them. Run it directly:

    python tests/test_connections.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this file directly (`python tests/test_connections.py`)
# by putting the project root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.llm_service import LLMServiceError, llm_service
from services.tts_service import TTSServiceError, tts_service
from services.whisper_service import WhisperServiceError, whisper_service


def test_llm() -> None:
    print("\n[1/3] Testing LLM service...")
    try:
        response = llm_service.generate(
            prompt="Reply with exactly one word: 'connected'.",
            system="You are a connectivity test. Follow instructions exactly.",
        )
        print(
            f"    OK — model={response.model} reply={response.text!r} "
            f"tokens(in/out)={response.input_tokens}/{response.output_tokens}"
        )
    except LLMServiceError as exc:
        print(f"    FAILED — {exc}")


def test_whisper(sample_audio_path: str | None) -> None:
    print("\n[2/3] Testing speech-to-text service...")
    if not sample_audio_path:
        print("    SKIPPED — no sample audio provided. "
              "Run with: python tests/test_connections.py path/to/sample.wav")
        return
    try:
        result = whisper_service.transcribe(sample_audio_path)
        print(f"    OK — text={result.text!r}")
    except WhisperServiceError as exc:
        print(f"    FAILED — {exc}")


def test_tts() -> None:
    print("\n[3/3] Testing TTS service (text-to-speech)...")
    try:
        result = tts_service.synthesize("This is an AURA connection test.")
        print(f"    OK — audio written to {result.audio_path}")
    except TTSServiceError as exc:
        print(f"    FAILED — {exc}")


if __name__ == "__main__":
    sample_audio = sys.argv[1] if len(sys.argv) > 1 else None

    print("=" * 50)
    print("AURA — Phase 1 Connection Test")
    print("=" * 50)

    test_llm()
    test_whisper(sample_audio)
    test_tts()

    print("\nDone.")