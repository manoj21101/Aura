"""
Fixed messages AURA shows without asking an LLM.

They are written in advance so the wording is predictable when it matters
most, and so they still work when the LLM is unavailable.
"""

# {phone} is filled in from agents/escalation_agent.py, the one place the
# helpline number is kept.
SAFETY_MESSAGE = (
    "Thank you for telling me. It sounds like you may be going through a hard "
    "time, and you don't have to handle it alone. You can call Tele MANAS on "
    "{phone}. It's free, confidential and open 24 hours a day. If you can, let "
    "someone you trust know how you're feeling. If you or someone else is in "
    "immediate danger, call 112 now."
)

FOLLOW_UP_QUESTION = (
    "I want to make sure I understand. Could you tell me a little more about "
    "how you're feeling?"
)

CHECK_IN_FAILED_MESSAGE = (
    "Sorry, something went wrong and I couldn't give you a proper reply. Please "
    "try again. If you need support, you can call the helpline below at any time."
)

# Saved instead of an LLM summary after a high-risk check-in.
HIGH_RISK_SUMMARY = "High-risk check-in. AURA shared the helpline."
