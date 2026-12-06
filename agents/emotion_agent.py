"""
Emotion Agent

Responsible for analysing the user's transcript and producing a structured
EmotionAnalysis object.

This agent NEVER talks directly to ChatOpenAI. All LLM access goes through
services.llm_service, using generate_structured() for schema-enforced
output — this replaced manual JSON extraction (fence-stripping, regex
{...} matching) after evaluation showed reasoning models occasionally
emit chain-of-thought text instead of clean JSON (see tests/eval_results.json,
case neutral_03, pre-fix). instructor validates against the schema and
auto-retries with the validation error before we ever see a failure here.

Does NOT compute risk_level — that's agents/risk_agent.py's job,
deterministically, from this agent's output. See models/emotion.py's
docstring for why that split matters.
"""

from __future__ import annotations

from loguru import logger
from pydantic import BaseModel, Field, field_validator

from config.constants import EmotionLabel
from models.emotion import EmotionAnalysis
from services.llm_service import llm_service, LLMServiceError
from prompts.emotion_prompt import EMOTION_PROMPT


class _EmotionAnalysisSchema(BaseModel):
    """
    The schema instructor validates the LLM's response against.

    Kept separate from models.emotion.EmotionAnalysis (which is frozen
    and has no field constraints) so we can enforce stress_score/
    confidence bounds here — instructor uses these constraints to build
    the schema it shows the model AND to validate/reject out-of-range
    responses, triggering its auto-retry-with-correction if violated.
    """

    label: EmotionLabel
    stress_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("label", mode="before")
    @classmethod
    def _normalize_label(cls, v):
        # Explicitly construct the EmotionLabel instance ourselves rather
        # than returning a normalized string and relying on Pydantic to
        # coerce it — in some instructor/strict-validation code paths,
        # str -> Enum coercion is disabled ("Input should be an instance of
        # EmotionLabel" / is_instance_of errors), so we must hand back an
        # actual enum member here, not a string.
        if isinstance(v, EmotionLabel):
            return v
        if isinstance(v, str):
            return EmotionLabel(v.strip().lower())
        return v


class EmotionAgentError(RuntimeError):
    """Raised when emotion analysis fails."""


class EmotionAgent:
    """
    Detect emotion from a conversation transcript.

    Output:
        EmotionAnalysis
    """

    def analyse(self, transcript: str) -> EmotionAnalysis:
        prompt = f"""
{EMOTION_PROMPT}

Conversation:
{transcript}
"""
        try:
            parsed = llm_service.generate_structured(
                prompt=prompt,
                response_model=_EmotionAnalysisSchema,
            )
        except LLMServiceError as exc:
            logger.exception(exc)
            raise EmotionAgentError("Emotion LLM failed.") from exc
        except Exception as exc:
            # instructor exhausts its own retries and raises a pydantic
            # ValidationError (or similar) if the model truly can't
            # produce a valid response after correction attempts.
            logger.exception(exc)
            raise EmotionAgentError(
                f"Emotion model could not produce valid structured output: {exc}"
            ) from exc

        result = EmotionAnalysis(
            label=parsed.label,
            stress_score=parsed.stress_score,
            confidence=parsed.confidence,
        )

        logger.info("Emotion analysis completed: {}", result.label)
        return result


emotion_agent = EmotionAgent()