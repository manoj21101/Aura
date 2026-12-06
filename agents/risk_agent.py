"""
Risk Agent

Converts an EmotionAnalysis into a final RiskLevel.

This agent intentionally does NOT call an LLM.
Risk assessment is deterministic, fast and explainable.
"""

from __future__ import annotations

from loguru import logger

from config.constants import (
    EmotionLabel,
    HIGH_RISK_EMOTIONS,
    RiskLevel,
    STRESS_SCORE_HIGH_THRESHOLD,
    STRESS_SCORE_MODERATE_THRESHOLD,
)
from models.emotion import EmotionAnalysis


class RiskAgent:
    """
    Calculates wellbeing risk from the detected emotion.
    """

    def analyse(self, emotion: EmotionAnalysis) -> RiskLevel:
        score = emotion.stress_score

        logger.info(
            "Evaluating risk | emotion={} score={}",
            emotion.label.value,
            score,
        )

        # Certain emotions immediately elevate risk.
        if emotion.label in HIGH_RISK_EMOTIONS:
            return RiskLevel.HIGH

        if score >= STRESS_SCORE_HIGH_THRESHOLD:
            return RiskLevel.HIGH

        if score >= STRESS_SCORE_MODERATE_THRESHOLD:
            return RiskLevel.MODERATE

        return RiskLevel.LOW


risk_agent = RiskAgent()