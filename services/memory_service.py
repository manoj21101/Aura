"""
Memory Service — the only code path allowed to write to memory_records.

Enforces the architecture's privacy constraint at the code level, not just
by convention: it only ever accepts a MemoryRecord (which structurally
cannot contain a raw transcript — see models/conversation.py), so there's
no way for a caller to accidentally persist a full conversation even by
mistake.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

from loguru import logger

from config.constants import EmotionLabel, RiskLevel
from database.schema import ensure_employee, get_connection, init_db
from models.conversation import MemoryRecord


class MemoryServiceError(RuntimeError):
    """Raised when a memory read or write fails."""


class MemoryService:
    """
    Wrapper around the memory_records table.

    Agents (Phase 3) should depend on this class's public methods, never
    touch database/schema.py directly — this is what lets us swap SQLite
    for something else later without changing agent code.
    """

    def __init__(self, db_path: str | None = None) -> None:
        self._db_path = db_path
        self._ready = False

    def _connect(self) -> sqlite3.Connection:
        """Open the database, creating it on first use. The web app never
        calls this, so it never creates a database file."""
        if not self._ready:
            init_db(self._db_path)
            self._ready = True
        return get_connection(self._db_path)

    def save(self, record: MemoryRecord) -> None:
        """
        Persist a single conversation summary.

        Calls ensure_employee() on the SAME connection, in the SAME
        transaction, immediately before the insert — this is the actual
        fix for the FOREIGN KEY constraint failures that used to happen
        for any employee_id with no prior row. Idempotent (INSERT OR
        IGNORE), so this is safe to call on every single save with no
        extra cost after the first time for a given employee.
        """
        connection = self._connect()
        try:
            ensure_employee(connection, record.employee_id)

            connection.execute(
                """
                INSERT INTO memory_records
                    (employee_id, conversation_summary, emotion, stress_score, risk_level, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.employee_id,
                    record.conversation_summary,
                    record.emotion.value,
                    record.stress_score,
                    record.risk_level.value,
                    record.timestamp.isoformat(),
                ),
            )
            connection.commit()
        except Exception as exc:
            connection.rollback()
            logger.error("Failed to save memory record for {}: {}", record.employee_id, exc)
            raise MemoryServiceError(f"Failed to save memory record: {exc}") from exc
        finally:
            connection.close()

    def get_recent(self, employee_id: str, limit: int = 5) -> list[MemoryRecord]:
        """
        Return the most recent memory records for an employee, newest first.

        Used by the memory agent (Phase 3) to give the LLM historical
        context — e.g. "this employee has reported rising stress over the
        last 3 conversations."
        """
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT employee_id, conversation_summary, emotion, stress_score, risk_level, timestamp
                FROM memory_records
                WHERE employee_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (employee_id, limit),
            ).fetchall()
        except Exception as exc:
            logger.error("Failed to fetch memory records for {}: {}", employee_id, exc)
            raise MemoryServiceError(f"Failed to fetch memory records: {exc}") from exc
        finally:
            connection.close()

        return [
            MemoryRecord(
                employee_id=row["employee_id"],
                conversation_summary=row["conversation_summary"],
                emotion=EmotionLabel(row["emotion"]),
                stress_score=row["stress_score"],
                risk_level=RiskLevel(row["risk_level"]),
                timestamp=datetime.fromisoformat(row["timestamp"]),
            )
            for row in rows
        ]


# Module-level singleton — agents import this directly:
#   from services.memory_service import memory_service
memory_service = MemoryService()