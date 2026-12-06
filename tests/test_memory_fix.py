"""
Standalone test for the memory-persistence fix — verifies
services/memory_service.py can save and retrieve a record WITHOUT
touching Whisper, the LLM, or TTS. Bypasses the OpenRouter quota
entirely, since this is pure SQLite logic.

Run with:
    python test_memory_fix.py
"""

from __future__ import annotations

from datetime import datetime

from config.constants import EmotionLabel, RiskLevel
from models.conversation import MemoryRecord
from services.memory_service import memory_service

TEST_EMPLOYEE_ID = "TEST-EMP-0001"

fake_record = MemoryRecord(
    employee_id=TEST_EMPLOYEE_ID,
    conversation_summary="Test run to verify the employees FK fix works end to end.",
    emotion=EmotionLabel.CALM,
    stress_score=0.2,
    risk_level=RiskLevel.LOW,
    timestamp=datetime.now(),
)

print(f"Saving a test MemoryRecord for employee_id={TEST_EMPLOYEE_ID!r} ...")
memory_service.save(fake_record)
print("Save succeeded — no FOREIGN KEY error. ✅")

print("Reading it back via get_recent() ...")
records = memory_service.get_recent(TEST_EMPLOYEE_ID, limit=5)

assert len(records) >= 1, "Expected at least one record back, got none."
assert records[0].employee_id == TEST_EMPLOYEE_ID
assert records[0].conversation_summary == fake_record.conversation_summary

print(f"Retrieved {len(records)} record(s). Most recent:")
print(f"  {records[0].timestamp} — {records[0].conversation_summary!r}")
print("\nAll checks passed. The employees FK fix is working correctly.")