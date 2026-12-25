import re
import sqlite3

import pytest

from hello_llm.chat import store
from hello_llm.llm import Usage


@pytest.fixture
def db(tmp_path):
    conn = store.connect(tmp_path / "data" / "chat.db")
    yield conn
    conn.close()


@pytest.fixture
def user(db):
    return store.local_user_id(db)


def usage(i=10, c=0, o=5, rid="resp"):
    return Usage(input_tokens=i, cached_tokens=c, output_tokens=o, response_id=rid)


def save(db, session, turn_no, *, persona="assistant", cost=0.001, u=None, title="t"):
    store.save_turn(
        db, session, turn_no=turn_no, persona=persona, user_text=f"q{turn_no}", assistant_text=f"a{turn_no}",
        model="m", usage=u or usage(), cost_usd=cost, default_title=title,
    )


# ---------- schema ----------

def test_first_connect_creates_schema_and_data_dir(tmp_path):
    path = tmp_path / "data" / "chat.db"
    conn = store.connect(path)
    assert path.exists()
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(store.MIGRATIONS)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"users", "sessions", "messages", "usage"} <= tables
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    conn.close()


def test_second_connect_does_not_migrate_again(tmp_path):
    path = tmp_path / "chat.db"
    conn = store.connect(path)
    user = store.local_user_id(conn)
    save(conn, store.create_session(conn, user, "assistant"), 1)
    conn.close()
    conn = store.connect(path)  # would fail with "table users already exists" if re-run
    assert len(store.list_sessions(conn, store.local_user_id(conn))) == 1
    conn.close()


def test_failed_migration_leaves_no_partial_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "MIGRATIONS", ["CREATE TABLE a (x INTEGER); CREATE TABLE broken ("])
    conn = sqlite3.connect(tmp_path / "chat.db")
    with pytest.raises(sqlite3.Error):
        store.migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'a'").fetchone() is None


def test_local_user_is_created_once(db):
    assert store.local_user_id(db) == store.local_user_id(db)
    assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_times_are_utc_iso():
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", store.now_utc())


# ---------- sessions ----------

def test_public_ids_are_random_hex_not_sequential(db, user):
    a = store.create_session(db, user, "assistant")
    b = store.create_session(db, user, "assistant")
    assert re.fullmatch(r"[0-9a-f]{32}", a.public_id)
    assert a.public_id != b.public_id
    assert a.short_id == a.public_id[:8]


def test_find_by_full_id_and_by_prefix(db, user):
    s = store.create_session(db, user, "coder")
    assert store.find_session(db, user, s.public_id).id == s.id
    assert store.find_session(db, user, s.short_id.upper()).persona == "coder"


@pytest.mark.parametrize(
    ("ident", "reason"),
    [("1234567", "至少需要 8 位"), ("zzzzzzzz", "十六进制"), ("abcd%___", "十六进制"), ("00000000", "不存在")],
)
def test_find_rejects_bad_or_unknown_ids(db, user, ident, reason):
    store.create_session(db, user, "assistant")
    with pytest.raises(store.SessionLookupError) as exc:
        store.find_session(db, user, ident)
    assert reason in str(exc.value)


def test_find_ambiguous_prefix(db, user):
    a = store.create_session(db, user, "assistant")
    b = store.create_session(db, user, "assistant")
    for s, pid in ((a, "abcdef01" + "0" * 24), (b, "abcdef01" + "1" * 24)):
        db.execute("UPDATE sessions SET public_id = ? WHERE id = ?", (pid, s.id))
    db.commit()
    with pytest.raises(store.SessionLookupError) as exc:
        store.find_session(db, user, "abcdef01")
    assert "多个会话" in str(exc.value)
    assert store.find_session(db, user, "abcdef010").id == a.id


def test_sessions_are_scoped_to_their_user(db, user):
    with db:
        other = db.execute(
            "INSERT INTO users (public_id, name, created_at) VALUES ('u2', 'u2', ?)", (store.now_utc(),)
        ).lastrowid
    s = store.create_session(db, other, "assistant")
    assert store.list_sessions(db, user) == []
    with pytest.raises(store.SessionLookupError):
        store.find_session(db, user, s.public_id)


def test_list_orders_by_last_activity(db, user):
    a = store.create_session(db, user, "assistant")
    b = store.create_session(db, user, "assistant")
    save(db, b, 1)
    db.execute("UPDATE sessions SET updated_at = '2026-01-01T00:00:00Z' WHERE id = ?", (b.id,))
    db.commit()
    save(db, a, 1)
    assert [s.id for s in store.list_sessions(db, user)] == [a.id, b.id]


def test_list_skips_sessions_without_turns(db, user):
    store.create_session(db, user, "assistant")
    kept = store.create_session(db, user, "assistant")
    save(db, kept, 1)
    assert [s.id for s in store.list_sessions(db, user)] == [kept.id]


def test_delete_session_if_empty(db, user):
    empty = store.create_session(db, user, "assistant")
    store.update_title(db, empty, "只改了标题")
    used = store.create_session(db, user, "assistant")
    save(db, used, 1)
    assert store.delete_session_if_empty(db, empty) is True
    assert store.delete_session_if_empty(db, used) is False
    assert [row[0] for row in db.execute("SELECT id FROM sessions")] == [used.id]


def test_updates_persist_and_touch_updated_at(db, user):
    s = store.create_session(db, user, "assistant")
    db.execute("UPDATE sessions SET updated_at = '2026-01-01T00:00:00Z' WHERE id = ?", (s.id,))
    db.commit()
    store.update_title(db, s, "新标题")
    store.update_persona(db, s, "coder")
    store.save_summary(db, s, summary="摘要", upto=3, model="m", usage=None, cost_usd=None)
    fresh = store.get_session(db, s.id)
    assert (fresh.title, fresh.persona, fresh.summary, fresh.summarized_upto) == ("新标题", "coder", "摘要", 3)
    assert fresh.updated_at > "2026-01-01T00:00:00Z"
    assert fresh == s


# ---------- turns ----------

def test_save_turn_writes_both_messages_usage_and_default_title(db, user):
    s = store.create_session(db, user, "assistant")
    save(db, s, 1, title="第一条消息")
    save(db, s, 2, title="不该覆盖")
    assert store.count_turns(db, s.id) == 2
    assert store.get_session(db, s.id).title == "第一条消息"
    msgs = store.load_messages(db, s.id, 1)
    assert [(m.turn_no, m.role, m.content) for m in msgs] == [
        (1, "user", "q1"), (1, "assistant", "a1"), (2, "user", "q2"), (2, "assistant", "a2"),
    ]
    rows = db.execute("SELECT kind, message_id, response_id FROM usage ORDER BY id").fetchall()
    assistant_ids = [r[0] for r in db.execute("SELECT id FROM messages WHERE role = 'assistant' ORDER BY id")]
    assert [(r["kind"], r["message_id"]) for r in rows] == [("chat", assistant_ids[0]), ("chat", assistant_ids[1])]


def test_title_set_by_user_is_not_replaced_by_default(db, user):
    s = store.create_session(db, user, "assistant")
    store.update_title(db, s, "我的标题")
    save(db, s, 1, title="默认标题")
    assert store.get_session(db, s.id).title == "我的标题"


def test_save_turn_failure_writes_nothing(db, user):
    s = store.create_session(db, user, "assistant")
    save(db, s, 1)
    with pytest.raises(sqlite3.IntegrityError):
        save(db, s, 1)  # duplicate turn number: the assistant insert never runs
    assert store.count_turns(db, s.id) == 1
    assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
    assert db.execute("SELECT COUNT(*) FROM usage").fetchone()[0] == 1


def test_load_messages_range_and_persona(db, user):
    s = store.create_session(db, user, "assistant")
    for n in range(1, 6):
        save(db, s, n, persona="assistant" if n <= 2 else "coder")
    msgs = store.load_messages(db, s.id, 2, 4)
    assert sorted({m.turn_no for m in msgs}) == [2, 3, 4]
    assert {m.turn_no: m.persona for m in msgs} == {2: "assistant", 3: "coder", 4: "coder"}
    assert {m.turn_no for m in store.load_messages(db, s.id, 4)} == {4, 5}


def test_turn_without_usage_saves_messages_only(db, user):
    s = store.create_session(db, user, "assistant")
    store.save_turn(
        db, s, turn_no=1, persona="assistant", user_text="q", assistant_text="a",
        model="m", usage=None, cost_usd=None, default_title="q",
    )
    assert store.count_turns(db, s.id) == 1
    assert db.execute("SELECT COUNT(*) FROM usage").fetchone()[0] == 0


# ---------- stats ----------

def test_stats_by_kind_for_session_and_user(db, user):
    a = store.create_session(db, user, "assistant")
    b = store.create_session(db, user, "assistant")
    save(db, a, 1, u=usage(100, 20, 50), cost=0.01)
    save(db, a, 2, u=usage(200, 0, 60), cost=None)
    store.save_summary(db, a, summary="s", upto=0, model="m", usage=usage(30, 0, 10), cost_usd=0.002)
    save(db, b, 1, u=usage(1, 0, 1), cost=0.5)

    chat, summary = store.usage_stats(db, user, a.id)
    assert (chat.kind, chat.calls, chat.input_tokens, chat.cached_tokens, chat.output_tokens) == ("chat", 2, 300, 20, 110)
    assert chat.cost_usd == pytest.approx(0.01)  # the unknown-cost record is not counted
    assert chat.unknown_cost_calls == 1
    assert (summary.kind, summary.calls, summary.cost_usd, summary.unknown_cost_calls) == ("summary", 1, 0.002, 0)

    chat_all, _ = store.usage_stats(db, user)
    assert chat_all.calls == 3
    assert chat_all.cost_usd == pytest.approx(0.51)


def test_stats_empty(db, user):
    assert store.usage_stats(db, user) == []


def test_failure_after_both_messages_rolls_back_the_whole_turn(db, user, monkeypatch):
    s = store.create_session(db, user, "assistant")

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "_insert_usage", boom)
    with pytest.raises(sqlite3.OperationalError):
        save(db, s, 1)
    assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
    assert store.get_session(db, s.id).title == ""


def test_save_summary_writes_summary_and_usage_together(db, user, monkeypatch):
    s = store.create_session(db, user, "assistant")
    store.save_summary(db, s, summary="要点", upto=3, model="m", usage=usage(30, 0, 10, "resp_s"), cost_usd=None)
    row = db.execute("SELECT kind, message_id, response_id FROM usage").fetchone()
    assert (row["kind"], row["message_id"], row["response_id"]) == ("summary", None, "resp_s")

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "_insert_usage", boom)
    with pytest.raises(sqlite3.OperationalError):
        store.save_summary(db, s, summary="新要点", upto=6, model="m", usage=usage(), cost_usd=None)
    fresh = store.get_session(db, s.id)
    assert (fresh.summary, fresh.summarized_upto) == ("要点", 3)
