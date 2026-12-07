from __future__ import annotations

from typing import TypedDict

from config.constants import RiskLevel
from models.conversation import MemoryRecord
from models.emotion import EmotionAnalysis

class WellMindState(TypedDict, total=False):
    """
    Shared graph state.
    """

    # --- Identity ---
    employee_id: str

    # --- Speech pipeline ---
    input_audio_path: str
    transcript: str

    # --- Emotion / Risk ---
    emotion: EmotionAnalysis | None  # None when the analysis failed
    risk_level: RiskLevel
    risk_reassessed: bool

    # --- Memory ---
    memory_context: list[MemoryRecord]
    memory_saved: bool

    # --- Reflection ---
    conversation_summary: str

    # --- Escalation ---
    escalation_consent_given: bool
    escalation_pincode: str
    healthcare_recommendations: list[dict]

    # --- Response ---
    response_text: str
    response_audio_path: str

    # --- Routing ---
    route: str  # path taken: "failed", "safety", "follow_up" or "normal"
    use_memory: bool  # False for the web app, which saves nothing (default: True)
    follow_up_asked: bool  # set by the app once a follow-up has been asked
    needs_memory: bool
    needs_risk_check: bool
    needs_reflection: bool
    needs_escalation: bool