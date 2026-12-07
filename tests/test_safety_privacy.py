"""
Safety and privacy tests for the Streamlit app and the escalation agent.

They need no API key, microphone, network or extra packages. The microphone,
speech service and LangGraph workflow are replaced with fakes, and everything
runs in a temporary folder, so your real recordings and databases are untouched.

Run from the project root:
    python tests/test_safety_privacy.py -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy  # noqa: F401  (loaded once here so the fakes do not trigger a reload)
from streamlit.testing.v1 import AppTest

from agents.escalation_agent import EscalationAgent, EscalationAgentError

HELPLINE = "14416"


class EscalationAgentTests(unittest.TestCase):
    def test_helpline_needs_no_consent_or_pincode(self):
        self.assertIn(HELPLINE, EscalationAgent().get_helpline()["phone"])

    def test_local_lookup_without_consent_is_refused(self):
        with self.assertRaises(EscalationAgentError):
            EscalationAgent().get_recommendations(pincode="560001", consent_given=False)


class AppTests(unittest.TestCase):
    def setUp(self):
        # The app uses relative paths, so a temporary working folder isolates it.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.recordings = Path("assets/mic_input")
        Path("data").mkdir()
        Path("data/hospitals.json").write_text(
            '[{"name": "Test Hospital", "phone": "000", "address": "A", "pincode": "560001"}]'
        )
        Path("data/psychologists.json").write_text("[]")

        self.risk = "high"
        self.transcribe = lambda path: "a test message"
        self.existed_during_transcription = []

        def speech_to_text(path):
            self.existed_during_transcription.append(Path(path).exists())
            return self.transcribe(path)

        self.sent = []
        self.route = None

        def invoke(state):
            self.sent.append(state)
            if self.route == "crash":
                raise RuntimeError("workflow crashed")
            if self.route == "failed":
                return {"route": "failed", "emotion": None, "response_text": "failed"}
            emotion = SimpleNamespace(label="sad", stress_score=0.9, confidence=0.9)
            return {"emotion": emotion, "risk_level": self.risk,
                    "conversation_summary": "summary", "response_text": "reply",
                    "route": self.route}

        fakes = {
            "sounddevice": types.ModuleType("sounddevice"),
            "soundfile": types.ModuleType("soundfile"),
            "agents.speech_agent": types.ModuleType("agents.speech_agent"),
            "graph.workflow": types.ModuleType("graph.workflow"),
        }
        fakes["sounddevice"].query_devices = lambda: [{"name": "Fake mic", "max_input_channels": 1}]
        fakes["sounddevice"].rec = lambda *args, **kwargs: b"audio"
        fakes["sounddevice"].wait = lambda: None
        fakes["soundfile"].write = lambda path, *args, **kwargs: Path(path).write_bytes(b"audio")
        fakes["agents.speech_agent"].speech_agent = SimpleNamespace(
            speech_to_text=speech_to_text, text_to_speech=lambda text: None
        )
        fakes["graph.workflow"].workflow = SimpleNamespace(invoke=invoke)
        patcher = mock.patch.dict(sys.modules, fakes)
        patcher.start()
        self.addCleanup(patcher.stop)

    def record(self) -> AppTest:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.click(app, "Start Recording")
        self.assertEqual(self.existed_during_transcription, [True])
        return app

    def click(self, app: AppTest, label: str) -> None:
        next(b for b in app.button if label in b.label).click().run()
        self.assertFalse(app.exception)

    @staticmethod
    def text(app: AppTest) -> str:
        return "\n".join(m.value for m in app.markdown)

    def test_high_risk_shows_helpline_before_any_choice(self):
        app = self.record()
        self.assertIn(HELPLINE, self.text(app))
        self.assertNotIn("Test Hospital", self.text(app))
        self.assertFalse([t for t in app.text_input if t.label == "Pincode"])

    def test_helpline_stays_after_no_thanks(self):
        app = self.record()
        self.click(app, "No thanks")
        self.assertIn(HELPLINE, self.text(app))
        self.assertNotIn("Test Hospital", self.text(app))

    def test_hospitals_appear_only_after_consent(self):
        app = self.record()
        self.click(app, "Yes, please")
        self.assertIn(HELPLINE, self.text(app))
        self.assertNotIn("Test Hospital", self.text(app))
        next(t for t in app.text_input if t.label == "Pincode").input("560001").run()
        self.click(app, "Find support")
        self.assertIn("Test Hospital", self.text(app))
        self.assertEqual(self.text(app).count(HELPLINE), 1)

    def test_low_risk_does_not_show_helpline(self):
        self.risk = "low"
        self.assertNotIn(HELPLINE, self.text(self.record()))

    def test_failure_shows_error_and_helpline_and_removes_old_result(self):
        for route in ("failed", "crash"):
            with self.subTest(route=route):
                self.risk, self.route = "low", "normal"
                self.existed_during_transcription.clear()
                app = self.record()
                self.assertIn("Risk Level", self.text(app))
                self.route = route
                self.click(app, "Start Recording")
                self.assertIn("something went wrong", app.error[0].value)
                self.assertIn(HELPLINE, self.text(app))
                self.assertNotIn("Risk Level", self.text(app))

    def test_helpline_error_clears_after_a_successful_retry(self):
        self.risk, self.route = "low", "failed"
        app = self.record()
        self.route = "normal"
        self.click(app, "Start Recording")
        self.assertFalse(app.error)
        self.assertNotIn(HELPLINE, self.text(app))

    def test_follow_up_answer_is_combined_with_first_message(self):
        self.risk, self.route = "low", "follow_up"
        self.transcribe = lambda path: "first"
        app = self.record()
        self.assertNotIn("Risk Level", self.text(app))
        self.assertIn("to answer it", app.info[0].value)
        self.transcribe, self.route = (lambda path: "second"), "normal"
        self.click(app, "Start Recording")
        self.click(app, "Start Recording")
        self.assertEqual([(s["transcript"], s["follow_up_asked"]) for s in self.sent],
                         [("first", False), ("first\nsecond", True), ("second", False)])

    def test_follow_up_never_mixes_two_people(self):
        self.risk, self.route = "low", "follow_up"
        self.transcribe = lambda path: "first"
        app = self.record()
        next(t for t in app.text_input if t.label == "Employee ID").input("OTHER").run()
        self.transcribe = lambda path: "second"
        self.click(app, "Start Recording")
        self.assertEqual((self.sent[-1]["transcript"], self.sent[-1]["follow_up_asked"]), ("second", False))

    def test_recording_deleted_after_success(self):
        self.record()
        self.assertEqual(list(self.recordings.iterdir()), [])

    def test_recording_deleted_after_failure(self):
        def fail(path):
            raise RuntimeError("speech service down")

        self.transcribe = fail
        app = self.record()
        self.assertEqual(list(self.recordings.iterdir()), [])
        self.assertIn("speech service down", app.code[0].value)

    def test_recording_deleted_after_empty_transcript(self):
        self.transcribe = lambda path: "  "
        app = self.record()
        self.assertEqual(list(self.recordings.iterdir()), [])
        self.assertNotIn(".wav", app.code[0].value)


if __name__ == "__main__":
    unittest.main()
