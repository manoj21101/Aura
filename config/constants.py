"""
Static constants for AURA.

Anything that is a *fixed design decision* (not an environment-specific
value) lives here — emotion labels, risk thresholds, prompt-safe defaults.
Keeping these out of settings.py keeps "configuration" (env-driven) and
"domain constants" (code-driven) cleanly separated.
"""

from enum import StrEnum


class EmotionLabel(StrEnum):
    """Canonical emotion categories produced by the emotion agent."""

    CALM = "calm"
    STRESSED = "stressed"
    ANXIOUS = "anxious"
    SAD = "sad"
    FRUSTRATED = "frustrated"
    BURNT_OUT = "burnt_out"
    NEUTRAL = "neutral"


class RiskLevel(StrEnum):
    """Risk tiers produced by the risk agent; drives router decisions."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


# Stress score is a normalized 0.0–1.0 value produced by the emotion agent.
STRESS_SCORE_MODERATE_THRESHOLD: float = 0.4
STRESS_SCORE_HIGH_THRESHOLD: float = 0.7

# Emotions that, on their own, are enough to trigger a risk re-check
# regardless of stress score.
HIGH_RISK_EMOTIONS: frozenset[EmotionLabel] = frozenset(
    {EmotionLabel.BURNT_OUT, EmotionLabel.ANXIOUS}
)

# Below this confidence, AURA asks one follow-up question instead of guessing.
# The LLM reports its own confidence, so treat it as a rough signal only.
FOLLOW_UP_CONFIDENCE_THRESHOLD: float = 0.7

# Escalation must never happen without explicit, freshly-given consent.
CONSENT_REQUIRED_BEFORE_ESCALATION: bool = True

# Synthetic healthcare dataset paths (Phase 6 wires these in for real).
HOSPITALS_DATA_PATH: str = "data/hospitals.json"
PSYCHOLOGISTS_DATA_PATH: str = "data/psychologists.json"
EMPLOYEE_HISTORY_DATA_PATH: str = "data/synthetic_employee_history.json"

# Memory retention — only summaries are ever stored, never raw transcripts.
MEMORY_FIELDS: tuple[str, ...] = (
    "employee_id",
    "conversation_summary",
    "emotion",
    "stress_score",
    "risk_level",
    "timestamp",
)