"""
Conversation models.

Two distinct shapes here, deliberately kept separate:

  ConversationTurn — everything about a single voice exchange while it's
  live in the graph (Phase 4). This includes the raw transcript. It is
  NEVER written to the database — it only exists in memory for the
  duration of one request.

  MemoryRecord — the summary-only shape that DOES get persisted, per the
  architecture's privacy constraint. Field set matches
  config.constants.MEMORY_FIELDS exactly; if you add a field here, add it
  there too, and vice versa, or memory_service's field-matching check will
  fail loudly (by design — see memory_service.py).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from config.constants import EmotionLabel, RiskLevel
from models.emotion import EmotionAnalysis


class ConversationTurn(BaseModel):
    """
    One live voice exchange, in-memory only.
    This is what flows through the LangGraph state (graph/state.py) while
    a request is being processed. It is intentionally NOT stored — only
    MemoryRecord.from_turn() ever gets written to disk.
    """
    model_config = ConfigDict(frozen=True)
    employee_id: str
    transcript: str
    emotion: EmotionAnalysis
    risk: RiskLevel
    timestamp: datetime


class MemoryRecord(BaseModel):
    """
    The only shape that gets persisted from a conversation.

    Deliberately excludes the raw transcript — only a summary, per the
    privacy constraint that AURA must never store full conversations.
    """

    model_config = ConfigDict(frozen=True)

    employee_id: str
    conversation_summary: str
    emotion: EmotionLabel
    stress_score: float
    risk_level: RiskLevel
    timestamp: datetime

    @classmethod
    def from_turn(cls, turn: ConversationTurn, conversation_summary: str) -> "MemoryRecord":
        """
        Build the persisted record from a live turn plus a summary string.

        The summary itself is produced by the reflection agent (Phase 3) —
        this classmethod just assembles the final persisted shape from
        pieces that already exist, so agents don't need to know the
        persisted field layout themselves.
        """
        return cls(
            employee_id=turn.employee_id,
            conversation_summary=conversation_summary,
            emotion=turn.emotion.label,
            stress_score=turn.emotion.stress_score,
            risk_level=turn.risk,
            timestamp=turn.timestamp,
        )