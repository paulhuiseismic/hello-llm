"""SQLite storage for chat: the only module that writes SQL. Standard SQL only, so it can move to
Postgres later. Times are UTC ISO-8601 text; ids exposed to users are `public_id`, never `id`."""

import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from hello_llm.llm import Usage

LOCK_TIMEOUT_SECONDS = 5.0
LOCAL_USER = "local"
SHORT_ID_LENGTH = 8
ID_PREFIX_PATTERN = re.compile(r"[0-9a-f]{8,32}")

KIND_CHAT = "chat"
KIND_SUMMARY = "summary"

# One script per schema version; MIGRATIONS[i] upgrades version i to i + 1.
MIGRATIONS = [
    """
    CREATE TABLE users (
        id          INTEGER PRIMARY KEY,
        public_id   TEXT NOT NULL UNIQUE,
        name        TEXT NOT NULL,
        created_at  TEXT NOT NULL
    );
    CREATE TABLE sessions (
        id               INTEGER PRIMARY KEY,
        public_id        TEXT NOT NULL UNIQUE,
        user_id          INTEGER NOT NULL REFERENCES users(id),
        title            TEXT NOT NULL DEFAULT '',
        persona          TEXT NOT NULL,
        summary          TEXT,
        summarized_upto  INTEGER NOT NULL DEFAULT 0,
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL
    );
    CREATE INDEX sessions_user_updated ON sessions (user_id, updated_at);
    CREATE TABLE messages (
        id          INTEGER PRIMARY KEY,
        session_id  INTEGER NOT NULL REFERENCES sessions(id),
        turn_no     INTEGER NOT NULL,
        role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        persona     TEXT NOT NULL,
        content     TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        UNIQUE (session_id, turn_no, role)
    );
    CREATE TABLE usage (
        id             INTEGER PRIMARY KEY,
        user_id        INTEGER NOT NULL REFERENCES users(id),
        session_id     INTEGER NOT NULL REFERENCES sessions(id),
        message_id     INTEGER REFERENCES messages(id),
        kind           TEXT NOT NULL CHECK (kind IN ('chat', 'summary')),
        model          TEXT NOT NULL,
        response_id    TEXT,
        input_tokens   INTEGER NOT NULL,
        cached_tokens  INTEGER NOT NULL,
        output_tokens  INTEGER NOT NULL,
        cost_usd       REAL,
        created_at     TEXT NOT NULL
    );
    CREATE INDEX usage_user_created ON usage (user_id, created_at);
    """,
]


@dataclass
class Session:
    id: int
    public_id: str
    user_id: int
    title: str
    persona: str
    summary: str | None
    summarized_upto: int
    created_at: str
    updated_at: str

    @property
    def short_id(self) -> str:
        return self.public_id[:SHORT_ID_LENGTH]


@dataclass(frozen=True)
class Message:
    turn_no: int
    role: str
    persona: str
    content: str


@dataclass(frozen=True)
class KindStats:
    kind: str
    calls: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float  # sum over records with a known cost
    unknown_cost_calls: int


class SessionLookupError(Exception):
    """--resume could not resolve to exactly one session; the message says why."""


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=LOCK_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    for target, script in enumerate(MIGRATIONS[version:], start=version + 1):
        try:
            # executescript would commit statement by statement; one explicit transaction per
            # version keeps a failed migration from leaving half a schema behind.
            conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {target};\nCOMMIT;")
        except sqlite3.Error:
            if conn.in_transaction:
                conn.rollback()
            raise


def local_user_id(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT id FROM users WHERE public_id = ?", (LOCAL_USER,)).fetchone()
    if row is not None:
        return row["id"]
    with conn:
        cur = conn.execute(
            "INSERT INTO users (public_id, name, created_at) VALUES (?, ?, ?)", (LOCAL_USER, LOCAL_USER, now_utc())
        )
    return cur.lastrowid


# ---------- sessions ----------

def create_session(conn: sqlite3.Connection, user_id: int, persona: str) -> Session:
    now = now_utc()
    with conn:
        cur = conn.execute(
            "INSERT INTO sessions (public_id, user_id, persona, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (uuid.uuid4().hex, user_id, persona, now, now),
        )
    return get_session(conn, cur.lastrowid)


def get_session(conn: sqlite3.Connection, session_id: int) -> Session:
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return Session(**dict(row))


def find_session(conn: sqlite3.Connection, user_id: int, ident: str) -> Session:
    """Resolve a full public id or a unique prefix of at least 8 characters."""
    ident = ident.strip().lower()
    if len(ident) < SHORT_ID_LENGTH:
        raise SessionLookupError(f"会话标识至少需要 {SHORT_ID_LENGTH} 位：{ident}")
    # Checked before LIKE so the input can never contain wildcards.
    if not ID_PREFIX_PATTERN.fullmatch(ident):
        raise SessionLookupError(f"会话标识只能是十六进制字符：{ident}")
    rows = conn.execute(
        "SELECT * FROM sessions WHERE user_id = ? AND public_id LIKE ? ORDER BY updated_at DESC LIMIT 2",
        (user_id, ident + "%"),
    ).fetchall()
    if not rows:
        raise SessionLookupError(f"会话不存在：{ident}")
    if len(rows) > 1:
        raise SessionLookupError(f"会话标识前缀 {ident} 匹配到多个会话，请提供更长的标识")
    return Session(**dict(rows[0]))


def list_sessions(conn: sqlite3.Connection, user_id: int) -> list[Session]:
    """Sessions with at least one saved turn, most recent first. Empty sessions (left behind
    when the process was killed before it could delete them) are not listed."""
    rows = conn.execute(
        "SELECT * FROM sessions s WHERE user_id = ?"
        " AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id)"
        " ORDER BY updated_at DESC, id DESC",
        (user_id,),
    ).fetchall()
    return [Session(**dict(row)) for row in rows]


def delete_session_if_empty(conn: sqlite3.Connection, session: Session) -> bool:
    """Delete the session if it has no saved turn. Returns True if it was deleted."""
    with conn:
        cur = conn.execute(
            "DELETE FROM sessions WHERE id = ?"
            " AND NOT EXISTS (SELECT 1 FROM messages WHERE session_id = ?)"
            " AND NOT EXISTS (SELECT 1 FROM usage WHERE session_id = ?)",
            (session.id, session.id, session.id),
        )
    return cur.rowcount == 1


def update_title(conn: sqlite3.Connection, session: Session, title: str) -> None:
    _update(conn, session, "title", title)


def update_persona(conn: sqlite3.Connection, session: Session, persona: str) -> None:
    _update(conn, session, "persona", persona)


def save_summary(
    conn: sqlite3.Connection,
    session: Session,
    *,
    summary: str,
    upto: int,
    model: str,
    usage: Usage | None,
    cost_usd: float | None,
) -> None:
    """The new summary, the turn it covers up to, and its usage in one transaction."""
    now = now_utc()
    with conn:
        conn.execute(
            "UPDATE sessions SET summary = ?, summarized_upto = ?, updated_at = ? WHERE id = ?",
            (summary, upto, now, session.id),
        )
        if usage is not None:
            _insert_usage(conn, session, KIND_SUMMARY, model, usage, cost_usd, None, now)
    session.summary, session.summarized_upto, session.updated_at = summary, upto, now


def _update(conn: sqlite3.Connection, session: Session, column: str, value: str) -> None:
    # `column` is always one of our own literals, never user input.
    now = now_utc()
    with conn:
        conn.execute(f"UPDATE sessions SET {column} = ?, updated_at = ? WHERE id = ?", (value, now, session.id))
    setattr(session, column, value)
    session.updated_at = now


# ---------- messages ----------

def count_turns(conn: sqlite3.Connection, session_id: int) -> int:
    row = conn.execute("SELECT MAX(turn_no) FROM messages WHERE session_id = ?", (session_id,)).fetchone()
    return row[0] or 0


def load_messages(conn: sqlite3.Connection, session_id: int, first_turn: int, last_turn: int | None = None) -> list[Message]:
    """Messages of turns first_turn..last_turn (inclusive; open-ended when last_turn is None)."""
    sql = "SELECT turn_no, role, persona, content FROM messages WHERE session_id = ? AND turn_no >= ?"
    params: list = [session_id, first_turn]
    if last_turn is not None:
        sql += " AND turn_no <= ?"
        params.append(last_turn)
    # 'assistant' < 'user' alphabetically, so sort the user message of a turn first explicitly.
    sql += " ORDER BY turn_no, CASE role WHEN 'user' THEN 0 ELSE 1 END"
    return [Message(**dict(row)) for row in conn.execute(sql, params).fetchall()]


def save_turn(
    conn: sqlite3.Connection,
    session: Session,
    *,
    turn_no: int,
    persona: str,
    user_text: str,
    assistant_text: str,
    model: str,
    usage: Usage | None,
    cost_usd: float | None,
    default_title: str,
) -> None:
    """Both messages, their usage and the session's activity time in one transaction."""
    now = now_utc()
    with conn:
        conn.execute(
            "INSERT INTO messages (session_id, turn_no, role, persona, content, created_at) VALUES (?, ?, 'user', ?, ?, ?)",
            (session.id, turn_no, persona, user_text, now),
        )
        cur = conn.execute(
            "INSERT INTO messages (session_id, turn_no, role, persona, content, created_at) VALUES (?, ?, 'assistant', ?, ?, ?)",
            (session.id, turn_no, persona, assistant_text, now),
        )
        if usage is not None:
            _insert_usage(conn, session, KIND_CHAT, model, usage, cost_usd, cur.lastrowid, now)
        # Only the first turn sets a title, and only if /title has not set one already.
        conn.execute(
            "UPDATE sessions SET updated_at = ?, title = CASE WHEN title = '' THEN ? ELSE title END WHERE id = ?",
            (now, default_title, session.id),
        )
    session.updated_at = now
    if not session.title:
        session.title = default_title


def _insert_usage(conn, session: Session, kind: str, model: str, usage: Usage, cost_usd, message_id, now: str) -> None:
    conn.execute(
        "INSERT INTO usage (user_id, session_id, message_id, kind, model, response_id,"
        " input_tokens, cached_tokens, output_tokens, cost_usd, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session.user_id, session.id, message_id, kind, model, usage.response_id or None,
            usage.input_tokens, usage.cached_tokens, usage.output_tokens, cost_usd, now,
        ),
    )


# ---------- stats ----------

def usage_stats(conn: sqlite3.Connection, user_id: int, session_id: int | None = None) -> list[KindStats]:
    sql = (
        "SELECT kind, COUNT(*) AS calls, SUM(input_tokens) AS input_tokens, SUM(cached_tokens) AS cached_tokens,"
        " SUM(output_tokens) AS output_tokens, COALESCE(SUM(cost_usd), 0) AS cost_usd,"
        " SUM(CASE WHEN cost_usd IS NULL THEN 1 ELSE 0 END) AS unknown_cost_calls"
        " FROM usage WHERE user_id = ?"
    )
    params: list = [user_id]
    if session_id is not None:
        sql += " AND session_id = ?"
        params.append(session_id)
    sql += " GROUP BY kind ORDER BY kind"
    return [KindStats(**dict(row)) for row in conn.execute(sql, params).fetchall()]
