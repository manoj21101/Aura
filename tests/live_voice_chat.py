"""
Live voice conversation loop — the full Phase 1 pipeline strung together:

    mic recording -> Whisper (gateway) -> LLM (gateway) -> TTS (local) -> playback

This is a manual smoke test for the pipeline, not part of the app itself.
The real conversational flow (with emotion/risk/memory routing) gets built
properly in Phases 2-4 via LangGraph; this script just proves the three
Phase 1 services work together end-to-end, live.

Run:
    python tests/live_voice_chat.py            # 5-second turns
    python tests/live_voice_chat.py 8          # 8-second turns

Press Ctrl+C at any time to quit.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sounddevice as sd
import soundfile as sf

from services.llm_service import LLMServiceError, llm_service
from services.tts_service import TTSServiceError, tts_service
from services.whisper_service import WhisperServiceError, whisper_service

SAMPLE_RATE = 16_000
RECORDING_PATH = Path("assets/tts_output/mic_turn.wav")

SYSTEM_PROMPT = (
    "You are a warm, concise conversational assistant. Keep replies to "
    "2-3 sentences so they are quick to listen to out loud."
)


def record(duration_seconds: float) -> Path:
    RECORDING_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\nRecording in:")
    for n in (3, 2, 1):
        print(f"  {n}...")
        time.sleep(1)
    print(f"Speak now ({duration_seconds:.0f}s)...")

    audio = sd.rec(
        int(duration_seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    print("Recording finished.")

    sf.write(RECORDING_PATH, audio, SAMPLE_RATE, subtype="PCM_16")
    return RECORDING_PATH


def play(audio_path: Path) -> None:
    data, samplerate = sf.read(audio_path)
    sd.play(data, samplerate)
    sd.wait()


def run_one_turn(duration_seconds: float) -> None:
    audio_path = record(duration_seconds)

    print("Transcribing...")
    try:
        transcription = whisper_service.transcribe(audio_path)
    except WhisperServiceError as exc:
        print(f"    Transcription FAILED — {exc}")
        return

    if not transcription.text:
        print("    (heard nothing — try again)")
        return

    print(f"You said: {transcription.text!r}")

    print("Thinking...")
    try:
        response = llm_service.generate(prompt=transcription.text, system=SYSTEM_PROMPT)
    except LLMServiceError as exc:
        print(f"    LLM FAILED — {exc}")
        return

    print(f"Assistant: {response.text}")

    print("Speaking...")
    try:
        synthesis = tts_service.synthesize(response.text)
        play(synthesis.audio_path)
    except TTSServiceError as exc:
        print(f"    TTS FAILED — {exc}")


if __name__ == "__main__":
    turn_duration = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0

    print("=" * 60)
    print("AURA — Live Voice Chat (pipeline smoke test)")
    print("Press Ctrl+C to quit.")
    print("=" * 60)

    try:
        while True:
            run_one_turn(turn_duration)
            print("\n--- press Enter for another turn, or Ctrl+C to quit ---")
            input()
    except KeyboardInterrupt:
        print("\nDone.")