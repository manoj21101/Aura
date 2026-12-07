"""
Tests for every path through graph/workflow.py.

The LLM is replaced with fakes, so there are no real calls. Everything runs in
a temporary folder with its own database, so your data and .env are untouched.

Run from the project root:
    python tests/test_routing.py -v
"""

from __future__ import annotations

import atexit
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The app opens its database when it is imported, so move first.
_folder = tempfile.TemporaryDirectory()
atexit.register(_folder.cleanup)
atexit.register(os.chdir, os.getcwd())
os.chdir(_folder.name)
os.environ.update(GENAI_API_KEY="fake-key", LLM_MODEL="fake-model", GENAI_BASE_URL="http://127.0.0.1:9/v1")

from loguru import logger

logger.remove()

from agents.memory_agent import MemoryAgentError
from config.constants import FOLLOW_UP_CONFIDENCE_THRESHOLD, EmotionLabel, RiskLevel
from graph.workflow import workflow
from services.llm_service import LLMServiceError, llm_service
from services.memory_service import memory_service

HELPLINE = "14416"
SECRET = "a private detail about my family"


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.employee = self.id()  # a separate person for each test
        self.llm_reply = self.patch(
            llm_service, "generate", return_value=SimpleNamespace(text="LLM text")
        )
        self.llm_emotion = self.patch(llm_service, "generate_structured")

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def check_in(self, label="calm", stress=0.1, confidence=0.9, **state):
        self.llm_emotion.return_value = SimpleNamespace(
            label=EmotionLabel(label), stress_score=stress, confidence=confidence
        )
        return workflow.invoke({"employee_id": self.employee, "transcript": SECRET, **state})

    def saved(self):
        return memory_service.get_recent(self.employee)

    # --- High risk ---

    def test_high_risk_uses_fixed_message_without_the_llm(self):
        result = self.check_in("sad", stress=0.9)
        self.assertEqual(result["route"], "safety")
        self.assertEqual(result["risk_level"], RiskLevel.HIGH)
        self.assertIn(HELPLINE, result["response_text"])
        self.llm_reply.assert_not_called()

    def test_high_risk_label_with_low_stress_is_still_high_risk(self):
        self.assertEqual(self.check_in("anxious", stress=0.1)["route"], "safety")

    def test_high_risk_is_never_delayed_by_a_follow_up(self):
        self.assertEqual(self.check_in("sad", stress=0.9, confidence=0.1)["route"], "safety")

    def test_high_risk_answer_to_a_follow_up_uses_safety_route(self):
        self.assertEqual(self.check_in("sad", stress=0.9, follow_up_asked=True)["route"], "safety")

    def test_high_risk_summary_has_no_personal_details(self):
        self.check_in("sad", stress=0.9)
        [record] = self.saved()
        self.assertEqual(record.risk_level, RiskLevel.HIGH)
        self.assertNotIn(SECRET, record.conversation_summary)

    def test_high_risk_message_survives_a_database_failure(self):
        self.patch(memory_service, "save", side_effect=self._memory_error())
        result = self.check_in("sad", stress=0.9)
        self.assertIn(HELPLINE, result["response_text"])
        self.assertFalse(result["memory_saved"])

    # --- Follow-up ---

    def test_low_confidence_asks_one_question_and_saves_nothing(self):
        for stress, risk in ((0.1, RiskLevel.LOW), (0.5, RiskLevel.MODERATE)):
            with self.subTest(risk=risk):
                result = self.check_in("sad", stress=stress, confidence=0.3)
                self.assertEqual(result["risk_level"], risk)
                self.assertEqual(result["route"], "follow_up")
                self.assertEqual(result["response_text"].count("?"), 1)
        self.llm_reply.assert_not_called()
        self.assertEqual(self.saved(), [])

    def test_follow_up_is_asked_only_once(self):
        result = self.check_in(confidence=0.3, follow_up_asked=True)
        self.assertEqual(result["route"], "normal")

    def test_confidence_exactly_at_the_limit_gets_a_normal_reply(self):
        result = self.check_in(confidence=FOLLOW_UP_CONFIDENCE_THRESHOLD)
        self.assertEqual(result["route"], "normal")

    # --- Normal ---

    def test_confident_low_and_moderate_risk_get_an_llm_reply(self):
        for stress in (0.1, 0.5):
            with self.subTest(stress=stress):
                result = self.check_in("stressed", stress=stress)
                self.assertEqual(result["route"], "normal")
                self.assertEqual(result["response_text"], "LLM text")
        self.assertEqual(len(self.saved()), 2)

    def test_normal_route_still_reports_a_database_failure(self):
        self.patch(memory_service, "save", side_effect=self._memory_error())
        with self.assertRaises(MemoryAgentError):
            self.check_in()

    # --- Without memory (the web app) ---

    def test_without_memory_every_route_works_and_opens_no_database(self):
        connect = self.patch(memory_service, "_connect")
        cases = [("sad", 0.9, 0.9, "safety", 0), ("calm", 0.1, 0.3, "follow_up", 0), ("calm", 0.1, 0.9, "normal", 1)]
        for label, stress, confidence, route, llm_replies in cases:
            with self.subTest(route=route):
                self.llm_reply.reset_mock()
                result = self.check_in(label, stress, confidence, use_memory=False)
                self.assertEqual(result["route"], route)
                self.assertEqual(self.llm_reply.call_count, llm_replies)
        connect.assert_not_called()

    # --- Failure ---

    def test_failed_analysis_has_no_risk_level_and_saves_nothing(self):
        for error in (LLMServiceError("down"), ValueError("bad output")):
            with self.subTest(error=error):
                self.llm_emotion.side_effect = error
                result = self.check_in()
                self.assertEqual(result["route"], "failed")
                self.assertNotIn("risk_level", result)
        self.llm_reply.assert_not_called()
        self.assertEqual(self.saved(), [])

    @staticmethod
    def _memory_error():
        from services.memory_service import MemoryServiceError

        return MemoryServiceError("disk full")


if __name__ == "__main__":
    unittest.main()
