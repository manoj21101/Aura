"""
Database schema for AURA — SQLite.

Two tables:

  employees      — minimal identity table. memory_records.employee_id is
                   a foreign key against this, per the original design.
                   Previously nothing ever inserted into this table, so
                   every memory save failed with a FOREIGN KEY constraint
                   error. ensure_employee() below is the real fix: call it
                   before any memory_records insert to auto-create the
                   employee row if it doesn't exist yet.

  memory_records — summary-only conversation history, written exclusively
                   by services/memory_service.py. Columns match exactly
                   what memory_service.py's INSERT/SELECT statements use.

Foreign keys are OFF by default in SQLite unless enabled per-connection,
so every connection here explicitly turns them on — otherwise this schema
would silently allow orphaned memory_records rows.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = "data/wellmind.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS memory_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    conversation_summary TEXT NOT NULL,
    emotion TEXT NOT NULL,
    stress_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(id)
);

CREATE INDEX IF NOT EXISTS idx_memory_records_employee_id
    ON memory_records(employee_id);
"""


def _resolve_path(db_path: str | None) -> Path:
    path = Path(db_path or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """
    Open a new connection with foreign keys enforced and row access by
    column name (memory_service.py reads rows via row["employee_id"]
    style access, which requires this row_factory).
    """
    connection = sqlite3.connect(str(_resolve_path(db_path)))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


def init_db(db_path: str | None = None) -> None:
    """Create the tables if they don't already exist. Safe to call every
    time MemoryService is constructed — CREATE TABLE IF NOT EXISTS is a
    no-op after the first run."""
    connection = get_connection(db_path)
    try:
        connection.executescript(_SCHEMA)
        connection.commit()
    finally:
        connection.close()


def ensure_employee(connection: sqlite3.Connection, employee_id: str) -> None:
    """
    Insert the employee row if it doesn't already exist.

    Call this on the SAME connection immediately before a memory_records
    insert, inside the same transaction, so the FOREIGN KEY constraint
    can never fail for a first-time employee_id. Idempotent — safe to
    call on every save.
    """
    connection.execute(
        "INSERT OR IGNORE INTO employees (id) VALUES (?);",
        (employee_id,),
    )