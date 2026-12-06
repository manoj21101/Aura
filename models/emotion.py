"""
Emotion model.

`risk_level` has been deliberately removed. It used to duplicate what
risk_agent.py computes deterministically from this same EmotionAnalysis
(see agents/risk_agent.py's analyse() method) — two independent
computations of the same value that could silently disagree. risk_agent.py
is now the single source of truth for RiskLevel; nothing should ask the
LLM to guess it a second time here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from config.constants import EmotionLabel


class EmotionAnalysis(BaseModel):
    """
    Structured output of the emotion agent (agents/emotion_agent.py).

    Deliberately does NOT include risk_level — see module docstring.
    RiskLevel is computed exactly once, by agents/risk_agent.py, from
    this object's label and stress_score.
    """

    model_config = ConfigDict(frozen=True)

    label: EmotionLabel
    stress_score: float
    confidence: float