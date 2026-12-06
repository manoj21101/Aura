from __future__ import annotations

from services.tts_service import tts_service
from services.whisper_service import whisper_service


class SpeechAgent:

    def speech_to_text(self, audio_path: str) -> str:

        result = whisper_service.transcribe(audio_path)

        return result.text

    def text_to_speech(self, text: str) -> str:

        result = tts_service.synthesize(text)

        return str(result.audio_path)


speech_agent = SpeechAgent()