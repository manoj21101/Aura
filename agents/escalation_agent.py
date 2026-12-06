"""
Escalation Agent

Looks up nearby support resources (hospitals, psychologists) by pincode,
plus the national Tele MANAS helpline, which is always included
regardless of location since it's a verified, free, 24/7 number that
works from anywhere in India.

The helpline is available through get_helpline() without consent or a
pincode, so it can be shown as soon as risk is high.

Per config.constants.CONSENT_REQUIRED_BEFORE_ESCALATION, this agent
refuses to look up hospitals or psychologists unless explicit consent is
passed in — this is enforced HERE, not just
at the UI layer, so a future caller can't accidentally skip the consent
check by calling this agent directly.

The hospital/psychologist data (data/hospitals.json,
data/psychologists.json) is clearly-labeled SAMPLE DATA — fabricated
names and placeholder phone numbers, not real institutions. Presenting
real institution names with made-up contact details would be actively
misleading to someone who may be in genuine distress; see
config/constants.py's own comment that these paths are placeholders
("Phase 6 wires these in for real"). Swap in a real, verified directory
before using this for anything beyond a demo.
"""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from config.constants import (
    CONSENT_REQUIRED_BEFORE_ESCALATION,
    HOSPITALS_DATA_PATH,
    PSYCHOLOGISTS_DATA_PATH,
)

# Tele MANAS — India's real, government-run, free, 24/7 mental health
# helpline. Verified and available unconditionally, without consent or a
# pincode, since it works nationwide and doesn't depend on
# the sample location data below.
NATIONAL_HELPLINE = {
    "name": "Tele MANAS",
    "type": "helpline",
    "phone": "14416 or 1800-891-4416",
    "description": "Free, confidential, 24/7 government mental health support line.",
}


class EscalationAgentError(RuntimeError):
    """Raised when escalation lookup fails or consent was not given."""


class EscalationAgent:
    """
    Consent-gated lookup of support resources near a given pincode.
    """

    def __init__(
        self,
        hospitals_path: str | Path = HOSPITALS_DATA_PATH,
        psychologists_path: str | Path = PSYCHOLOGISTS_DATA_PATH,
    ) -> None:
        self._hospitals_path = Path(hospitals_path)
        self._psychologists_path = Path(psychologists_path)

    @staticmethod
    def get_helpline() -> dict:
        """Return the national helpline. Never needs consent or a pincode."""
        return dict(NATIONAL_HELPLINE)

    @staticmethod
    def _load_json(path: Path) -> list[dict]:
        if not path.exists():
            logger.warning("Escalation data file not found: {}", path)
            return []
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to load escalation data from {}: {}", path, exc)
            return []

    def get_recommendations(
        self,
        pincode: str | None,
        consent_given: bool,
    ) -> dict:
        """
        Returns:
            {
                "helpline": {...national helpline, also available via get_helpline()...},
                "hospitals": [...],       # filtered by pincode if given
                "psychologists": [...],   # filtered by pincode if given
                "exact_match": bool,      # False if we fell back to showing everything
            }

        Raises EscalationAgentError if consent_given is False and
        CONSENT_REQUIRED_BEFORE_ESCALATION is True — this should never
        actually trigger if the UI already gates the call, but the
        architecture's consent constraint is enforced here too, not only
        at the UI layer.
        """
        if CONSENT_REQUIRED_BEFORE_ESCALATION and not consent_given:
            raise EscalationAgentError(
                "Local support lookup requested without consent — refusing. "
                "Consent must be explicitly given before this method is called."
            )

        hospitals = self._load_json(self._hospitals_path)
        psychologists = self._load_json(self._psychologists_path)

        exact_match = True
        if pincode:
            pincode = pincode.strip()
            matched_hospitals = [h for h in hospitals if h.get("pincode") == pincode]
            matched_psychologists = [p for p in psychologists if p.get("pincode") == pincode]

            if not matched_hospitals and not matched_psychologists:
                # No exact match — fall back to showing everything we have,
                # clearly flagged, rather than returning nothing.
                exact_match = False
                matched_hospitals = hospitals
                matched_psychologists = psychologists
        else:
            exact_match = False
            matched_hospitals = hospitals
            matched_psychologists = psychologists

        logger.info(
            "Escalation lookup for pincode={} -> {} hospital(s), {} psychologist(s), exact_match={}",
            pincode, len(matched_hospitals), len(matched_psychologists), exact_match,
        )

        return {
            "helpline": NATIONAL_HELPLINE,
            "hospitals": matched_hospitals,
            "psychologists": matched_psychologists,
            "exact_match": exact_match,
        }


escalation_agent = EscalationAgent()