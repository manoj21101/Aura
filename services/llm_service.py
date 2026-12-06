"""
LLM Service — the ONE reasoning/response model used across AURA.

Every agent (emotion, risk, response, reflection) uses this single service.
The backend is OpenAI-compatible, allowing easy switching between providers
such as OpenRouter, OpenAI, Groq, Together AI, etc.

Supports a comma-separated fallback chain via settings.llm_model (e.g.
"nvidia/nemotron-3-ultra-550b-a55b:free,openai/gpt-oss-20b:free,google/gemma-4-26b-a4b-it:free").
Free-tier OpenRouter models get deprecated, paywalled, or rate-limited
often (observed repeatedly in one session) — on a 402 (no credit), 404
(model unavailable) or 429 (rate limit exceeded), the service immediately
moves to the next model in the chain instead of retrying the same dead one. Other transient
errors (e.g. upstream 502s) still use retry-with-backoff against the
CURRENT model before falling through.

Two call paths are exposed:
  - generate(): free-text completion (used by reflection/response agents).
  - generate_structured(): schema-enforced output via instructor, used by
    agents that need reliable JSON (e.g. emotion_agent). This replaced
    manual JSON extraction (fence-stripping, regex {...} matching) after
    evaluation showed reasoning models occasionally emit chain-of-thought
    text instead of clean JSON — instructor validates against the target
    Pydantic model and auto-retries with the validation error before we
    ever see a failure.
"""
from __future__ import annotations

from dataclasses import dataclass
from json import JSONDecodeError
import time

import httpx
import instructor
import openai
from openai import OpenAI
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt

from config.settings import settings


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by the LLM."""

    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None


# 402: no credit. 404: model not available. 429: rate limited.
MODEL_UNAVAILABLE_STATUS_CODES = frozenset({402, 404, 429})


class LLMServiceError(RuntimeError):
    """Raised when an LLM request fails on every model in the fallback chain."""


def _is_model_unavailable_error(exc: Exception) -> bool:
    """
    True for errors that mean THIS model is done (deprecated, paywalled,
    or rate-limited) and we should move to the next one in the chain,
    rather than retrying the same model again.

    instructor can wrap the API error in an InstructorRetryException, so
    this follows the chain of causes to find the original error.

    Uses typed exception checks rather than substring matching on the
    error text — substring matching (e.g. "404" in str(exc)) is fragile
    to any error message that happens to contain those digits for
    unrelated reasons.
    """
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, openai.APIStatusError):
            return current.status_code in MODEL_UNAVAILABLE_STATUS_CODES
        current = current.__cause__
    return False


def _correction_retry() -> Retrying:
    """
    Let instructor re-ask once, with the validation error, when the JSON is
    invalid. API errors are never retried here; the service handles those.
    """
    return Retrying(
        stop=stop_after_attempt(2),
        retry=retry_if_exception_type((ValidationError, JSONDecodeError)),
    )


class LLMService:
    """
    Centralized LLM wrapper.

    Every agent should use this service instead of creating its own
    ChatOpenAI/OpenAI client.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        raw_model = model or settings.llm_model
        self._model_chain: list[str] = [
            m.strip() for m in raw_model.split(",") if m.strip()
        ]
        if not self._model_chain:
            raise ValueError("No models configured in LLM_MODEL.")

        self._api_key = api_key or settings.genai_api_key
        self._base_url = base_url or settings.genai_base_url
        self._max_tokens = max_tokens or settings.llm_max_tokens
        self._temperature = (
            temperature if temperature is not None else settings.llm_temperature
        )
        # Kept for LLMResponse.model on the plain generate() path — reports
        # whichever model last successfully served a request.
        self._model_name = self._model_chain[0]

        self._http_client = httpx.Client(
            verify=settings.genai_ssl_verify,
            timeout=60.0,
        )

        # Free-text clients (langchain ChatOpenAI) — one per model, built
        # up front so switching models mid-chain is just picking a
        # different pre-built client, not reconstructing.
        self._clients: dict[str, ChatOpenAI] = {
            name: self._build_client(name) for name in self._model_chain
        }

        # Structured-output clients: instructor wraps a raw openai.OpenAI
        # client (not the langchain one) with Pydantic schema validation
        # and automatic retry-with-correction if the model's raw response
        # doesn't parse/validate. JSON mode (not tool-calling) is used for
        # compatibility with free-tier models that don't support function
        # calling.
        self._structured_clients: dict[str, instructor.Instructor] = {
            name: instructor.from_openai(
                OpenAI(
                    base_url=self._base_url,
                    api_key=self._api_key,
                    http_client=self._http_client,
                    max_retries=0,  # this service does its own retries
                ),
                mode=instructor.Mode.JSON,
            )
            for name in self._model_chain
        }

        # Sticky index — once a model in the chain proves available, keep
        # using it for subsequent calls rather than always starting from
        # the top (avoids re-hitting a just-failed model every call).
        # Shared across generate() and generate_structured() since they
        # draw from the same underlying model availability.
        self._active_index = 0

    def _build_client(self, model_name: str) -> ChatOpenAI:
        return ChatOpenAI(
            base_url=self._base_url,
            api_key=self._api_key,
            model=model_name,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            timeout=60.0,
            http_client=self._http_client,
            max_retries=0,  # this service does its own retries
            extra_headers={
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "AURA",
            },
        )

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        """Free-text completion. Use generate_structured() instead when you
        need reliable JSON/schema-validated output."""
        messages = []
        if system:
            messages.append(("system", system))
        messages.append(("human", prompt))

        max_retries_per_model = 2
        last_exc: Exception | None = None

        for chain_offset in range(len(self._model_chain)):
            model_index = (self._active_index + chain_offset) % len(self._model_chain)
            model_name = self._model_chain[model_index]
            client = self._clients[model_name]

            for attempt in range(max_retries_per_model):
                try:
                    result = client.invoke(messages)
                    self._active_index = model_index  # stick with what worked
                    self._model_name = model_name
                    usage = (result.response_metadata or {}).get("token_usage", {})
                    return LLMResponse(
                        text=result.content,
                        model=model_name,
                        input_tokens=usage.get("prompt_tokens"),
                        output_tokens=usage.get("completion_tokens"),
                    )
                except Exception as exc:
                    last_exc = exc

                    if _is_model_unavailable_error(exc):
                        logger.warning(
                            f"Model '{model_name}' unavailable (402/404/429) — "
                            f"falling through to next model in chain: {exc}"
                        )
                        break  # stop retrying this model, try the next one

                    is_last_attempt_for_model = attempt == max_retries_per_model - 1
                    if is_last_attempt_for_model:
                        logger.warning(
                            f"Model '{model_name}' failed after "
                            f"{max_retries_per_model} attempts, "
                            f"falling through to next model in chain: {exc}"
                        )
                        break

                    wait_seconds = 2 ** attempt  # 1s, 2s
                    logger.warning(
                        f"LLM request to '{model_name}' failed "
                        f"(attempt {attempt + 1}/{max_retries_per_model}), "
                        f"retrying in {wait_seconds}s: {exc}"
                    )
                    time.sleep(wait_seconds)

        logger.exception("LLM request failed on every model in the fallback chain")
        raise LLMServiceError(str(last_exc)) from last_exc

    def generate_structured(
        self,
        prompt: str,
        response_model: type[BaseModel],
        system: str | None = None,
        max_retries_per_model: int = 2,
        max_tokens: int | None = None,
    ) -> BaseModel:
        """
        Like generate(), but returns a validated instance of response_model
        instead of raw text. Uses instructor under the hood — the model's
        response is checked against the schema, and instructor
        automatically re-prompts with the validation error if it doesn't
        parse/validate (see _correction_retry()),
        before we fall through to the next model in the chain if it
        still fails.

        max_tokens defaults to a larger budget than plain generate() calls,
        since reasoning models (e.g. nvidia/nemotron) emit internal
        chain-of-thought tokens before the actual JSON response — observed
        truncating structured output at self._max_tokens (sized for
        plain-text answers) before the JSON was complete.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        effective_max_tokens = max_tokens or max(self._max_tokens, 1024)

        last_exc: Exception | None = None

        for chain_offset in range(len(self._model_chain)):
            model_index = (self._active_index + chain_offset) % len(self._model_chain)
            model_name = self._model_chain[model_index]
            client = self._structured_clients[model_name]

            for attempt in range(max_retries_per_model):
                try:
                    result = client.chat.completions.create(
                        model=model_name,
                        response_model=response_model,
                        messages=messages,
                        max_retries=_correction_retry(),
                        temperature=self._temperature,
                        max_tokens=effective_max_tokens,
                        extra_headers={
                            "HTTP-Referer": "http://localhost:8501",
                            "X-Title": "AURA",
                        },
                    )
                    self._active_index = model_index
                    self._model_name = model_name
                    return result
                except Exception as exc:
                    last_exc = exc

                    if _is_model_unavailable_error(exc):
                        logger.warning(
                            f"Model '{model_name}' unavailable (402/404/429) for "
                            f"structured output — falling through to next "
                            f"model in chain: {exc}"
                        )
                        break

                    is_last_attempt_for_model = attempt == max_retries_per_model - 1
                    if is_last_attempt_for_model:
                        logger.warning(
                            f"Structured request to '{model_name}' failed after "
                            f"{max_retries_per_model} attempts, falling through "
                            f"to next model in chain: {exc}"
                        )
                        break

                    wait_seconds = 2 ** attempt
                    logger.warning(
                        f"Structured request to '{model_name}' failed "
                        f"(attempt {attempt + 1}/{max_retries_per_model}), "
                        f"retrying in {wait_seconds}s: {exc}"
                    )
                    time.sleep(wait_seconds)

        logger.exception(
            "Structured LLM request failed on every model in the fallback chain"
        )
        raise LLMServiceError(str(last_exc)) from last_exc


# Singleton used across the project
llm_service = LLMService()