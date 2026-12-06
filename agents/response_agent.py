"""
Response Agent

Generates the final response shown to the employee.
"""

from __future__ import annotations

from loguru import logger

from prompts.response_prompt import RESPONSE_PROMPT
from services.llm_service import (
    llm_service,
    LLMServiceError,
)
from models.conversation import MemoryRecord
from models.emotion import EmotionAnalysis
from config.constants import RiskLevel


class ResponseAgentError(RuntimeError):
    pass


class ResponseAgent:

    def generate(
        self,
        transcript: str,
        emotion: EmotionAnalysis,
        risk: RiskLevel,
        memories: list[MemoryRecord],
    ) -> str:

        if memories:

            history = "\n".join(
                f"- {m.conversation_summary}"
                for m in memories
            )

        else:

            history = "No previous conversations."

        prompt = f"""
{RESPONSE_PROMPT}

Current Conversation

{transcript}

Detected Emotion

{emotion.label.value}

Stress Score

{emotion.stress_score:.2f}

Risk Level

{risk.value}

Previous Summaries

{history}
"""

        try:

            response = llm_service.generate(prompt)

            logger.info("Response generated.")

            return response.text.strip()

        except LLMServiceError as exc:

            logger.exception(exc)

            raise ResponseAgentError(
                "Failed to generate response."
            ) from exc


response_agent = ResponseAgent()