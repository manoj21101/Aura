"""
Reflection Agent

Creates a privacy-safe conversation summary.

Only this summary is stored in memory.
Raw conversations must never be persisted.
"""

from __future__ import annotations

from loguru import logger

from prompts.reflection_prompt import REFLECTION_PROMPT
from services.llm_service import (
    llm_service,
    LLMServiceError,
)


class ReflectionAgentError(RuntimeError):
    """Raised when reflection generation fails."""


class ReflectionAgent:
    """
    Produces a concise summary suitable for long-term memory.
    """

    def summarise(
        self,
        transcript: str,
    ) -> str:

        prompt = f"""
{REFLECTION_PROMPT}

Conversation transcript:
\"\"\"
{transcript}
\"\"\"

Summary:
"""

        try:

            result = llm_service.generate(prompt)

            summary = result.text.strip()

            logger.info("Reflection summary generated.")

            return summary

        except LLMServiceError as exc:

            logger.exception(exc)

            raise ReflectionAgentError(
                "Unable to generate reflection summary."
            ) from exc


reflection_agent = ReflectionAgent()