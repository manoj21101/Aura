"""
Tests for retries and model fallback in services/llm_service.py.

They use a small fake API on this computer, so they need no API key or
internet access and make no real LLM calls.

Run from the project root:
    python tests/test_llm_fallback.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# These override .env, so your real key and provider are never used here.
os.environ.update(
    GENAI_API_KEY="fake-key",
    GENAI_BASE_URL="http://127.0.0.1:9/v1",
    LLM_MODEL="unused",
    NO_PROXY="127.0.0.1",
    no_proxy="127.0.0.1",
    LANGCHAIN_TRACING_V2="false",
)

from loguru import logger
from pydantic import BaseModel, Field

logger.remove()

from services.llm_service import LLMService, LLMServiceError


class Score(BaseModel):
    score: float = Field(ge=0.0, le=1.0)


class FakeAPI(BaseHTTPRequestHandler):
    """Answers from `script`: {model: [(status, text), ...]}. The last entry repeats."""

    script: dict = {}
    requests: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        seen = sum(r["model"] == body["model"] for r in self.requests)
        self.requests.append(body)
        answers = self.script[body["model"]]
        status, text = answers[min(seen, len(answers) - 1)]
        if status == 200:
            payload = {
                "id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        else:
            payload = {"error": {"message": text, "code": status}}
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


GOOD = (200, '{"score": 0.5}')


class FallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeAPI)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeAPI.requests = []
        patcher = mock.patch("services.llm_service.time.sleep")  # skip real waiting
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def calls(self, script: dict, chain: str):
        """Yield (function name, result, models requested) for both functions."""
        for name in ("generate", "generate_structured"):
            FakeAPI.requests, FakeAPI.script = [], script
            self.sleep.reset_mock()
            service = LLMService(api_key="fake-key", model=chain, base_url=self.url)
            if name == "generate":
                result = service.generate("hello").text
            else:
                result = service.generate_structured("hello", Score).score
            yield name, result, [r["model"] for r in FakeAPI.requests]

    def check_blocked(self, status: int):
        for name, result, models in self.calls({"blocked": [(status, "no")], "backup": [GOOD]}, "blocked,backup"):
            with self.subTest(function=name):
                self.assertEqual(models, ["blocked", "backup"])
                self.assertIn(result, ('{"score": 0.5}', 0.5))
                self.sleep.assert_not_called()

    def test_402_no_credit_moves_on_after_one_request(self):
        self.check_blocked(402)

    def test_404_missing_model_moves_on_after_one_request(self):
        self.check_blocked(404)

    def test_429_rate_limit_moves_on_after_one_request(self):
        self.check_blocked(429)

    def test_temporary_500_is_retried_on_the_same_model(self):
        for name, _, models in self.calls({"main": [(500, "oops"), GOOD], "backup": [GOOD]}, "main,backup"):
            with self.subTest(function=name):
                self.assertEqual(models, ["main", "main"])
                self.sleep.assert_called_once_with(1)

    def test_repeated_500_moves_to_the_next_model(self):
        for name, _, models in self.calls({"main": [(500, "oops")], "backup": [GOOD]}, "main,backup"):
            with self.subTest(function=name):
                self.assertEqual(models, ["main", "main", "backup"])

    def test_invalid_json_is_corrected_using_the_error(self):
        FakeAPI.script = {"main": [(200, '{"score": 7}'), GOOD]}
        service = LLMService(api_key="fake-key", model="main", base_url=self.url)
        self.assertEqual(service.generate_structured("hello", Score).score, 0.5)
        self.assertEqual(len(FakeAPI.requests), 2)
        self.assertIn("less than or equal to 1", json.dumps(FakeAPI.requests[1]["messages"]))

    def test_rate_limit_during_correction_moves_on(self):
        FakeAPI.script = {"main": [(200, '{"score": 7}'), (429, "slow down")], "backup": [GOOD]}
        service = LLMService(api_key="fake-key", model="main,backup", base_url=self.url)
        service.generate_structured("hello", Score)
        self.assertEqual([r["model"] for r in FakeAPI.requests], ["main", "main", "backup"])

    def test_error_when_every_model_is_blocked(self):
        FakeAPI.script = {"a": [(429, "no")], "b": [(402, "no")]}
        service = LLMService(api_key="fake-key", model="a,b", base_url=self.url)
        with self.assertRaises(LLMServiceError):
            service.generate_structured("hello", Score)
        self.assertEqual([r["model"] for r in FakeAPI.requests], ["a", "b"])


class SettingsTests(unittest.TestCase):
    def test_missing_model_gives_a_clear_error_without_the_key(self):
        env = {k: v for k, v in os.environ.items() if k != "LLM_MODEL"}
        env.update(PYTHONPATH=str(ROOT), GENAI_API_KEY="secret-value")
        with tempfile.TemporaryDirectory() as folder:  # no .env here
            run = subprocess.run([sys.executable, "-c", "import config.settings"],
                                 cwd=folder, env=env, capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Missing or invalid settings: LLM_MODEL", run.stderr)
        self.assertNotIn("secret-value", run.stderr)


if __name__ == "__main__":
    unittest.main()
