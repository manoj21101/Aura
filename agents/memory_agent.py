"""
Memory Agent

Thin wrapper around services.memory_service — the agent-facing interface
that graph/workflow.py calls into. Keeps the graph decoupled from the
persistence layer, same pattern as SpeechAgent wrapping the Whisper/TTS
services.

This agent never touches database/schema.py or raw transcripts directly;
it only ever deals in MemoryRecord, per the architecture's privacy
constraint enforced in memory_service.py.
"""

from __future__ import annotations

from loguru import logger

from models.conversation import MemoryRecord
from services.memory_service import memory_service, MemoryServiceError

DEFAULT_RECENT_LIMIT = 5


class MemoryAgentError(RuntimeError):
    """Raised when retrieving or saving memory fails."""


class MemoryAgent:
    """
    Agent-facing entry point for conversation memory.

    Used by graph/workflow.py:
        memory_agent.retrieve(employee_id)  -> list[MemoryRecord]
        memory_agent.save(record)           -> None
    """

    def retrieve(self, employee_id: str, limit: int = DEFAULT_RECENT_LIMIT) -> list[MemoryRecord]:
        """
        Fetch this employee's most recent memory records, newest first.

        Returns an empty list (rather than raising) when there's simply no
        history yet for this employee, or on lookup failure — memory
        context is an enrichment, not a hard dependency, so the graph
        should still be able to proceed without it.
        """
        try:
            records = memory_service.get_recent(employee_id, limit=limit)
        except MemoryServiceError as exc:
            logger.warning("Memory retrieval failed for {}: {}", employee_id, exc)
            return []

        logger.info("Retrieved {} memory record(s) for {}", len(records), employee_id)
        return records

    def save(self, record: MemoryRecord) -> None:
        """
        Persist a single MemoryRecord. Raises on failure.

        This used to catch-and-log instead of raising, as a stopgap for a
        FOREIGN KEY constraint bug (the employees table was never
        populated). That's now fixed properly — see
        database/schema.py's ensure_employee(), called from
        memory_service.save() in the same transaction as the insert — so
        a save failure here now means a REAL problem (disk full, DB
        corruption, etc.), and should surface rather than be silently
        swallowed again.
        """
        try:
            memory_service.save(record)
        except MemoryServiceError as exc:
            logger.error("Memory save failed for {}: {}", record.employee_id, exc)
            raise MemoryAgentError(f"Failed to save memory record: {exc}") from exc

        logger.info("Saved memory record for {}", record.employee_id)


memory_agent = MemoryAgent()