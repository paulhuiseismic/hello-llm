"""SQLite storage for filemate: tool calls and token usage. The only filemate module with SQL.

Neither table stores file contents. Times are UTC ISO-8601 text.
"""

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from hello_llm.chat.store import LOCK_TIMEOUT_SECONDS, now_utc
from hello_llm.llm import Usage

LOCAL_USER = "local"
PREVIEW_CHARS = 200
MAX_ARGUMENTS_CHARS = 2000

OK = "ok"
ERROR = "error"
DENIED = "denied"
CANCELLED = "cancelled"
APPROVED = "approved"  # `approval` is APPROVED, DENIED or None (not needed)

# One script per schema version; MIGRATIONS[i] upgrades version i to i + 1.
MIGRATIONS = [
    """
    CREATE TABLE tool_calls (
        id           INTEGER PRIMARY KEY,
        user_id      TEXT NOT NULL,
        session_id   TEXT NOT NULL,
        turn_no      INTEGER NOT NULL,
        tool         TEXT NOT NULL,
        arguments    TEXT NOT NULL,
        status       TEXT NOT NULL CHECK (status IN ('ok', 'error', 'denied', 'cancelled')),
        approval     TEXT CHECK (approval IN ('approved', 'denied')),
        duration_ms  REAL NOT NULL,
        error        TEXT,
        created_at   TEXT NOT NULL
    );
    CREATE INDEX tool_calls_session ON tool_calls (session_id);
    CREATE INDEX tool_calls_created ON tool_calls (created_at);
    CREATE TABLE usage (
        id             INTEGER PRIMARY KEY,
        user_id        TEXT NOT NULL,
        session_id     TEXT NOT NULL,
        turn_no        INTEGER NOT NULL,
        model          TEXT NOT NULL,
        response_id    TEXT,
        input_tokens   INTEGER NOT NULL,
        cached_tokens  INTEGER NOT NULL,
        output_tokens  INTEGER NOT NULL,
        cost_usd       REAL,
        created_at     TEXT NOT NULL
    );
    CREATE INDEX usage_session ON usage (session_id);
    CREATE INDEX usage_created ON usage (created_at);
    """,
]


@dataclass(frozen=True)
class ToolCall:
    turn_no: int
    tool: str
    arguments: str  # JSON from shorten_arguments
    status: str
    approval: str | None = None
    duration_ms: float = 0.0  # 0 when nothing was executed
    error: str | None = None
    created_at: str = field(default_factory=now_utc)


@dataclass(frozen=True)
class ToolStats:
    tool: str
    calls: int
    ok: int
    error: int
    denied: int
    cancelled: int
    avg_ms: float | None  # over executed calls; None if there were none
    max_ms: float | None


@dataclass(frozen=True)
class UsageStats:
    requests: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float  # sum over requests with a known cost
    unknown_cost_requests: int


def connect(path: Path) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=LOCK_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    for target, script in enumerate(MIGRATIONS[version:], start=version + 1):
        try:
            # One transaction per version: a failed migration leaves nothing half-created.
            conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {target};\nCOMMIT;")
        except sqlite3.Error:
            if conn.in_transaction:
                conn.rollback()
            raise
    return conn


# ---------- tool calls ----------

def shorten_arguments(tool: str, raw: str) -> str:
    """The arguments as they are logged: long values are cut, and file content is reduced to
    its length and first characters. Arguments that are not a JSON object are kept as raw text."""
    try:
        args = json.loads(raw)
    except ValueError:
        args = None
    if not isinstance(args, dict):
        return _dump({"raw": raw[:PREVIEW_CHARS]})
    short = {}
    for key, value in args.items():
        if tool == "write_file" and key == "content" and isinstance(value, str):
            short[key] = {"chars": len(value), "preview": value[:PREVIEW_CHARS]}
        else:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            short[key] = value if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "…"
    result = _dump(short)
    return result if len(result) <= MAX_ARGUMENTS_CHARS else _dump({"raw": raw[:PREVIEW_CHARS]})


def _dump(value: dict) -> str:
    # JSON may carry lone surrogates ("\ud800"), which SQLite cannot store.
    return json.dumps(value, ensure_ascii=False).encode("utf-8", errors="replace").decode("utf-8")


def save_tool_call(conn: sqlite3.Connection, user_id: str, session_id: str, call: ToolCall) -> None:
    with conn:
        conn.execute(
            "INSERT INTO tool_calls (user_id, session_id, turn_no, tool, arguments, status, approval,"
            " duration_ms, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id, session_id, call.turn_no, call.tool, call.arguments, call.status, call.approval,
                call.duration_ms, call.error, call.created_at,
            ),
        )


def recent_tool_calls(conn: sqlite3.Connection, user_id: str, limit: int) -> list[ToolCall]:
    rows = conn.execute(
        "SELECT turn_no, tool, arguments, status, approval, duration_ms, error, created_at"
        " FROM tool_calls WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()
    return [ToolCall(**dict(row)) for row in rows]


def tool_stats(conn: sqlite3.Connection, user_id: str, session_id: str | None = None) -> list[ToolStats]:
    where, params = _scope(user_id, session_id)
    rows = conn.execute(
        "SELECT tool, COUNT(*) AS calls,"
        " SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok,"
        " SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error,"
        " SUM(CASE WHEN status = 'denied' THEN 1 ELSE 0 END) AS denied,"
        " SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled,"
        # Calls that never ran have duration 0; AVG and MAX skip the NULLs.
        " AVG(CASE WHEN duration_ms > 0 THEN duration_ms END) AS avg_ms,"
        " MAX(CASE WHEN duration_ms > 0 THEN duration_ms END) AS max_ms"
        f" FROM tool_calls {where} GROUP BY tool ORDER BY calls DESC, tool",
        params,
    ).fetchall()
    return [ToolStats(**dict(row)) for row in rows]


# ---------- token usage ----------

def save_usage(
    conn: sqlite3.Connection, user_id: str, session_id: str, turn_no: int, model: str, usage: Usage, cost_usd: float | None
) -> None:
    """One model request. `cost_usd` is a snapshot at the current price; None: no price known."""
    with conn:
        conn.execute(
            "INSERT INTO usage (user_id, session_id, turn_no, model, response_id, input_tokens,"
            " cached_tokens, output_tokens, cost_usd, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id, session_id, turn_no, model, usage.response_id or None, usage.input_tokens,
                usage.cached_tokens, usage.output_tokens, cost_usd, now_utc(),
            ),
        )


def usage_stats(conn: sqlite3.Connection, user_id: str, session_id: str | None = None) -> UsageStats:
    where, params = _scope(user_id, session_id)
    row = conn.execute(
        "SELECT COUNT(*) AS requests, COALESCE(SUM(input_tokens), 0) AS input_tokens,"
        " COALESCE(SUM(cached_tokens), 0) AS cached_tokens, COALESCE(SUM(output_tokens), 0) AS output_tokens,"
        " COALESCE(SUM(cost_usd), 0) AS cost_usd,"
        " COALESCE(SUM(CASE WHEN cost_usd IS NULL THEN 1 ELSE 0 END), 0) AS unknown_cost_requests"
        f" FROM usage {where}",
        params,
    ).fetchone()
    return UsageStats(**dict(row))


def _scope(user_id: str, session_id: str | None) -> tuple[str, list[str]]:
    if session_id is None:
        return "WHERE user_id = ?", [user_id]
    return "WHERE user_id = ? AND session_id = ?", [user_id, session_id]
