"""
storage.py
----------
Lightweight persistence layer for the Interview Trainer Agent.

Previously, every mock-interview session, score, and skill analysis lived
only in Streamlit's in-memory `st.session_state` and vanished on refresh —
meaning the "Progress Dashboard" couldn't actually show progress *over
time*, only within a single browser tab's current session. That's a real
gap for a product meant to build user confidence over multiple practice
sessions.

This module adds a small SQLite-backed store (file-based, zero external
dependencies, ships in the Python standard library) so:
  - Mock interview sessions and per-answer scores persist across restarts.
  - The dashboard can show trend-over-time (average score by session date),
    not just the current session.

SQLite is deliberately chosen for the local/demo deployment: no extra
service to provision, works out of the box on Streamlit Community Cloud,
IBM Code Engine, or any container. For a multi-instance production
deployment (the "Scalability" story), swap DB_PATH-based sqlite3 calls
here for a hosted database — e.g. IBM Cloud Databases for PostgreSQL, or
Cloudant — the function signatures below are written so that swap is a
drop-in replacement; nothing in app.py needs to change.
"""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Dict, List

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "app.db")


@contextmanager
def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                job_role TEXT NOT NULL,
                experience_level TEXT,
                average_score REAL,
                questions_answered INTEGER,
                skill_match_pct REAL,
                created_at REAL NOT NULL,
                answers_json TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_name
            ON sessions (candidate_name)
        """)


def save_session(candidate_name: str, job_role: str, experience_level: str,
                  average_score: float, answers: List[Dict[str, Any]],
                  skill_match_pct: float = None) -> int:
    """Persists one completed mock-interview session. Returns the new row id."""
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO sessions
               (candidate_name, job_role, experience_level, average_score,
                questions_answered, skill_match_pct, created_at, answers_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (candidate_name, job_role, experience_level, average_score,
             len(answers), skill_match_pct, time.time(), json.dumps(answers)),
        )
        return cur.lastrowid


def get_history(candidate_name: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Returns past sessions for this candidate, most recent first."""
    init_db()
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT id, candidate_name, job_role, experience_level,
                      average_score, questions_answered, skill_match_pct, created_at
               FROM sessions
               WHERE candidate_name = ?
               ORDER BY created_at DESC
               LIMIT ?""",
            (candidate_name, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_session_answers(session_id: int) -> List[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT answers_json FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return json.loads(row["answers_json"]) if row else []
