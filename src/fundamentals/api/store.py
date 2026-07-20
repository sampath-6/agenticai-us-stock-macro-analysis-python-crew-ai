"""Chat session persistence — sqlite3 stdlib, one local file.

App state (sessions, messages) is deliberately separate from the financial
data stores: data/app.db here, facts in DuckDB, narrative in Chroma.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    company    TEXT NOT NULL,
    ticker     TEXT NOT NULL,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    route      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


def _db_path() -> Path:
    settings.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    return settings.duckdb_path.parent / "app.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA)
    # Migration: session kind ("ratios" | "dcf") added after first release.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    if "kind" not in cols:
        conn.execute(
            "ALTER TABLE sessions ADD COLUMN kind TEXT NOT NULL DEFAULT 'ratios'"
        )
    # Migration: structured payload (JSON) for messages the UI renders visually.
    mcols = {r[1] for r in conn.execute("PRAGMA table_info(messages)")}
    if "payload" not in mcols:
        conn.execute("ALTER TABLE messages ADD COLUMN payload TEXT")
    # Migration: runtime trace (JSON: ticker/question/route/steps) — which
    # agent did what, captured via the CrewAI event bus (agents/trace.py).
    if "trace" not in mcols:
        conn.execute("ALTER TABLE messages ADD COLUMN trace TEXT")
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_session(company: str, ticker: str, title: str, kind: str = "ratios") -> dict:
    sid = uuid.uuid4().hex
    with _conn() as c:
        c.execute(
            "INSERT INTO sessions (id, company, ticker, title, created_at, kind) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (sid, company, ticker, title, _now(), kind),
        )
    return get_session(sid)


def get_session(session_id: str) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    return dict(row) if row else None


def list_sessions() -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT s.*, "
            "  (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count "
            "FROM sessions s ORDER BY s.created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_session(session_id: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    return cur.rowcount > 0


def add_message(
    session_id: str, role: str, content: str, route: str = "",
    payload: str | None = None, trace: str | None = None,
) -> dict:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO messages (session_id, role, content, route, created_at, "
            "payload, trace) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, role, content, route, _now(), payload, trace),
        )
        row = c.execute(
            "SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
    return dict(row)


def list_messages(session_id: str) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def list_traces(limit: int = 10) -> list[dict]:
    """Most recent chat runs that have a captured trace — newest first."""
    with _conn() as c:
        rows = c.execute(
            "SELECT m.id, m.session_id, m.trace, m.created_at, "
            "  s.ticker, s.company "
            "FROM messages m JOIN sessions s ON s.id = m.session_id "
            "WHERE m.trace IS NOT NULL "
            "ORDER BY m.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
