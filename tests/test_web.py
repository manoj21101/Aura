"""
Tests for the web app in web/server.py.

Speech-to-text and the LLM are replaced with fakes, so no API key, microphone
or internet access is needed. Everything runs in a temporary folder.

Run from the project root:
    python tests/test_web.py -v
"""

from __future__ import annotations

import asyncio
import atexit
import io
import os
import sys
import tempfile
import time
import unittest
import wave
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_folder = tempfile.TemporaryDirectory()
atexit.register(_folder.cleanup)
atexit.register(os.chdir, os.getcwd())
os.chdir(_folder.name)
os.environ.update(GENAI_API_KEY="secret-key", LLM_MODEL="fake-model",
                  GENAI_BASE_URL="http://127.0.0.1:9/v1", WHISPER_PROVIDER="gateway")

# Catch everything the server logs, starting before it sets up logging.
LOG = io.StringIO()
with redirect_stderr(LOG):
    from web import server

from fastapi.testclient import TestClient

from agents.escalation_agent import NATIONAL_HELPLINE
from config.constants import EmotionLabel
from services.llm_service import LLMServiceError, llm_service
from services.whisper_service import WhisperServiceError, whisper_service

SECRET = "a private detail about my family"


def make_wav(seconds=1.0, channels=1, width=2, rate=16_000) -> bytes:
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(b"\0" * int(seconds * rate) * channels * width)
    return data.getvalue()


class WebTests(unittest.TestCase):
    def setUp(self):
        LOG.seek(0)
        LOG.truncate()
        self.client = TestClient(server.app, base_url="http://localhost:8000")
        self.speech = self.patch(whisper_service, "transcribe", side_effect=self.hear)
        self.emotion = self.patch(llm_service, "generate_structured")
        self.reply = self.patch(llm_service, "generate", return_value=SimpleNamespace(text="LLM reply"))
        self.audio_paths = []

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def hear(self, path):
        self.assertTrue(Path(path).exists())
        self.audio_paths.append(Path(path))
        return SimpleNamespace(text=SECRET)

    def transcribe(self, audio):
        return self.client.post("/api/transcribe", content=audio)

    def check_in(self, label="calm", stress=0.1, confidence=0.9, message=SECRET, **extra):
        self.emotion.return_value = SimpleNamespace(
            label=EmotionLabel(label), stress_score=stress, confidence=confidence
        )
        return self.client.post("/api/check-in", json={"message": message, **extra})

    # --- Page and health ---

    def test_health_makes_no_llm_call(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.emotion.assert_not_called()

    def test_page_loads_with_the_same_helpline_as_the_app(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.text.count(NATIONAL_HELPLINE["phone"]), 2)  # the alert and the footer
        for name in ("app.js", "style.css"):
            self.assertEqual(self.client.get(f"/static/{name}").status_code, 200)

    def test_other_host_names_are_refused(self):
        self.assertEqual(self.client.get("/health", headers={"host": "evil.example"}).status_code, 400)

    # --- Speech to text ---

    def test_recording_is_transcribed_then_deleted(self):
        response = self.transcribe(make_wav())
        self.assertEqual(response.json(), {"text": SECRET})
        self.assertFalse(self.audio_paths[0].exists())

    def test_recording_is_deleted_when_transcription_fails(self):
        def fail(path):
            self.hear(path)
            raise WhisperServiceError(SECRET)

        self.speech.side_effect = fail
        response = self.transcribe(make_wav())
        self.assertEqual(response.status_code, 502)
        self.assertNotIn(SECRET, response.text)
        self.assertFalse(self.audio_paths[0].exists())

    def test_bad_recordings_are_refused_before_reaching_the_speech_service(self):
        cases = {
            "not audio": (b"hello", 415), "nothing": (b"", 415), "stereo": (make_wav(channels=2), 415),
            "8-bit": (make_wav(width=1), 415), "no sound": (make_wav(0), 422),
            "too long": (make_wav(40, rate=8_000), 413),
            "too large": (b"x" * (server.MAX_AUDIO_BYTES + 1), 413),
        }
        for name, (audio, status) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.transcribe(audio).status_code, status)
        self.speech.assert_not_called()

    def test_silence_gives_a_clear_message(self):
        self.speech.side_effect = lambda path: SimpleNamespace(text="  ")
        response = self.transcribe(make_wav())
        self.assertEqual(response.status_code, 422)
        self.assertIn("couldn't hear", response.json()["detail"])

    # --- Check-in ---

    def test_normal_reply(self):
        data = self.check_in("stressed", 0.5).json()
        self.assertEqual(data, {"route": "normal", "reply": "LLM reply", "show_helpline": False,
                                "emotion": "stressed", "stress_score": 0.5, "risk_level": "moderate"})

    def test_high_risk_shows_helpline_without_an_llm_reply(self):
        data = self.check_in("sad", 0.9).json()
        self.assertEqual((data["route"], data["show_helpline"], data["risk_level"]), ("safety", True, "high"))
        self.reply.assert_not_called()

    def test_follow_up_is_asked_once_and_hides_the_unsure_result(self):
        data = self.check_in(confidence=0.2).json()
        self.assertEqual((data["route"], data["emotion"], data["risk_level"]), ("follow_up", None, None))
        self.assertEqual(self.check_in(confidence=0.2, follow_up_asked=True).json()["route"], "normal")

    def test_failures_are_errors_and_never_a_low_risk_result(self):
        self.emotion.side_effect = LLMServiceError(SECRET)
        failed_analysis = self.check_in()
        self.emotion.side_effect = None
        self.reply.side_effect = LLMServiceError(SECRET)
        failed_reply = self.check_in()
        for response in (failed_analysis, failed_reply):
            self.assertEqual(response.status_code, 502)
            self.assertEqual(list(response.json()), ["detail"])
            self.assertNotIn(SECRET, response.text)

    def test_bad_messages_are_refused_without_repeating_them(self):
        for message in ("", "   ", SECRET * 1000):
            with self.subTest(length=len(message)):
                response = self.check_in(message=message)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn(SECRET, response.text)
        self.emotion.assert_not_called()

    def test_slow_work_times_out(self):
        self.emotion.side_effect = lambda **kwargs: time.sleep(0.5)
        with mock.patch.object(server, "TIMEOUT_SECONDS", 0.05):
            self.assertEqual(self.check_in().status_code, 504)

    def test_server_stays_responsive_during_slow_work(self):
        async def both():
            slow = asyncio.create_task(server.run_step("slow", lambda: time.sleep(0.4), "failed"))
            await asyncio.sleep(0.05)
            start = time.perf_counter()
            await server.health()
            waited = time.perf_counter() - start
            await slow
            return waited

        self.assertLess(asyncio.run(both()), 0.2)

    # --- Privacy ---

    def test_logs_have_times_but_never_messages_or_keys(self):
        self.transcribe(make_wav())
        self.check_in()
        self.emotion.side_effect = LLMServiceError(SECRET)
        self.check_in()
        self.speech.side_effect = WhisperServiceError(SECRET)
        self.transcribe(make_wav())
        log = LOG.getvalue()
        self.assertRegex(log, r"check-in ok in \d+\.\d\ds")
        self.assertIn("transcribe WhisperServiceError", log)
        for private in (SECRET, "LLM reply", "secret-key"):
            self.assertNotIn(private, log)

    def test_nothing_is_saved(self):
        self.transcribe(make_wav())
        self.check_in()
        self.check_in("sad", 0.9)
        self.assertEqual(list(Path.cwd().iterdir()), [])


if __name__ == "__main__":
    unittest.main()
