import json
import sqlite3

import pytest

from hello_llm.filemate import store
from hello_llm.filemate.store import ToolCall
from hello_llm.llm import Usage


@pytest.fixture
def db(tmp_path):
    conn = store.connect(tmp_path / "data" / "filemate.db")
    yield conn
    conn.close()


def save(db, session="s1", user="local", **fields):
    call = ToolCall(**{"turn_no": 1, "tool": "list_files", "arguments": "{}", "status": "ok", **fields})
    store.save_tool_call(db, user, session, call)
    return call


def test_reopening_keeps_data_and_does_not_migrate_again(tmp_path):
    path = tmp_path / "filemate.db"
    conn = store.connect(path)
    save(conn)
    conn.close()
    conn = store.connect(path)  # would fail with "table already exists" if re-run
    assert len(store.recent_tool_calls(conn, "local", 10)) == 1
    conn.close()


def test_failed_migration_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "MIGRATIONS", ["CREATE TABLE a (x INTEGER); CREATE TABLE broken ("])
    with pytest.raises(sqlite3.Error):
        store.connect(tmp_path / "x.db")
    conn = sqlite3.connect(tmp_path / "x.db")
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
    conn.close()


# ---------- logged arguments ----------

def test_file_content_is_reduced_to_length_and_preview():
    raw = json.dumps({"path": "a.txt", "content": "字" * 20000})
    assert json.loads(store.shorten_arguments("write_file", raw)) == {
        "path": "a.txt", "content": {"chars": 20000, "preview": "字" * 200},
    }


@pytest.mark.parametrize("raw", ['{"path": "a' + "x" * 5000, "[1, 2]", "null", ""])
def test_arguments_that_are_not_an_object_are_kept_as_cut_raw_text(raw):
    assert json.loads(store.shorten_arguments("write_file", raw)) == {"raw": raw[:200]}


def test_other_long_values_are_cut():
    result = json.loads(store.shorten_arguments("read_file", json.dumps({"path": "p" * 300, "n": 5, "x": list(range(500))})))
    assert result["path"] == "p" * 200 + "…" and result["n"] == 5 and len(result["x"]) == 201
    many = json.dumps({f"key{i}": "v" * 100 for i in range(100)})
    assert len(store.shorten_arguments("read_file", many)) < 300


def test_lone_surrogates_can_be_stored(db):
    save(db, arguments=store.shorten_arguments("read_file", '{"path": "\\ud800"}'))
    assert len(store.recent_tool_calls(db, "local", 1)) == 1


# ---------- queries ----------

def test_recent_calls_newest_first_across_sessions(db):
    first = save(db, session="s1", tool="read_file", status="error", error="不存在", duration_ms=1.5)
    second = save(db, session="s2", tool="delete_file", status="ok", approval="approved", duration_ms=2.0)
    save(db, user="someone else")
    assert store.recent_tool_calls(db, "local", 10) == [second, first]
    assert store.recent_tool_calls(db, "local", 1) == [second]


def test_tool_stats_counts_and_times(db):
    save(db, tool="delete_file", status="ok", approval="approved", duration_ms=10)
    save(db, tool="delete_file", status="denied", approval="denied")
    save(db, tool="delete_file", status="cancelled", approval="denied")
    save(db, tool="list_files", duration_ms=2)
    save(db, tool="list_files", duration_ms=4)
    save(db, tool="list_files", duration_ms=0, status="error")
    save(db, tool="read_file", status="error")
    save(db, session="s2", tool="list_files", duration_ms=100)
    stats = {s.tool: s for s in store.tool_stats(db, "local", "s1")}
    assert stats["delete_file"] == store.ToolStats("delete_file", 3, 1, 0, 1, 1, 10, 10)
    assert stats["list_files"] == store.ToolStats("list_files", 3, 2, 1, 0, 0, 3, 4)
    assert stats["read_file"].avg_ms is None and stats["read_file"].max_ms is None
    assert {s.tool: s.calls for s in store.tool_stats(db, "local")}["list_files"] == 4


@pytest.mark.parametrize("fields", [{"status": "done"}, {"approval": "maybe"}])
def test_invalid_states_are_rejected(db, fields):
    with pytest.raises(sqlite3.IntegrityError):
        save(db, **fields)


def test_usage_sums_and_unknown_costs(db):
    store.save_usage(db, "local", "s1", 1, "m", Usage(100, 20, 5, "r1"), 0.5)
    store.save_usage(db, "local", "s1", 1, "m", Usage(200, 0, 6, "r2"), None)
    store.save_usage(db, "local", "s2", 1, "m", Usage(1000, 0, 7, ""), 0.25)
    assert store.usage_stats(db, "local", "s1") == store.UsageStats(2, 300, 20, 11, 0.5, 1)
    assert store.usage_stats(db, "local") == store.UsageStats(3, 1300, 20, 18, 0.75, 1)
    assert store.usage_stats(db, "local", "none") == store.UsageStats(0, 0, 0, 0, 0, 0)
