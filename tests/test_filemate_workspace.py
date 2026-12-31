import os
import subprocess
import sys

import pytest

from hello_llm.filemate import workspace as ws
from hello_llm.filemate.workspace import WorkspaceError


@pytest.fixture
def root(tmp_path):
    path = (tmp_path / "workspace").resolve()
    path.mkdir()
    return path


@pytest.fixture
def outside(tmp_path):
    path = tmp_path / "outside"
    path.mkdir()
    (path / "secret.txt").write_text("secret todo", encoding="utf-8")
    return path


def make_link(link, target):
    """A directory link that needs no special rights: a junction on Windows."""
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True, timeout=10)
    else:
        link.symlink_to(target, target_is_directory=True)


# ---------- paths ----------

@pytest.mark.parametrize(
    "path",
    [
        "../.env", "a/../../.env", "a/..", "..\\x", "..",
        "/etc/hosts", "\\windows", "\\\\server\\share\\a.txt", "//server/share",
        "C:\\Windows\\win.ini", "C:x", "a.txt:hidden", "a\0b",
        "a.txt.", "a.txt ", "dir./a", ".. /x", "...",
        "CON", "nul.txt", "sub/COM1", "aux .txt", "", "  ",
    ],
)
def test_unsafe_paths_are_refused(root, path):
    with pytest.raises(WorkspaceError):
        ws.resolve(root, path)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (".", ""), ("notes/todo.md", "notes/todo.md"), ("notes\\todo.md", "notes/todo.md"),
        ("./a//b", "a/b"), (".gitignore", ".gitignore"), ("console.txt", "console.txt"), ("中文 名.txt", "中文 名.txt"),
    ],
)
def test_relative_paths_stay_inside(root, path, expected):
    assert ws.resolve(root, path) == root / expected


@pytest.mark.parametrize("path", ["out", "out/secret.txt", "out/new.txt"])
def test_links_are_refused(root, outside, path):
    make_link(root / "out", outside)
    with pytest.raises(WorkspaceError, match="链接"):
        ws.resolve(root, path)


def test_link_to_inside_is_refused_too(root):
    (root / "real").mkdir()
    make_link(root / "alias", root / "real")
    with pytest.raises(WorkspaceError, match="链接"):
        ws.resolve(root, "alias")


def test_file_symlink_is_refused(root, outside):
    try:
        (root / "s.txt").symlink_to(outside / "secret.txt")
    except OSError:
        pytest.skip("no permission to create symbolic links on this machine")
    with pytest.raises(WorkspaceError, match="链接"):
        ws.read_file(root, "s.txt")


def test_walk_never_enters_links(root, outside):
    (root / "d").mkdir()
    (root / "d" / "a.txt").write_text("a")
    make_link(root / "d" / "out", outside)
    assert [(ws.relative(root, p), kind) for p, kind in ws.walk(root)] == [
        ("d", "folder"), ("d/a.txt", "file"), ("d/out", "link"),
    ]


# ---------- list, read, stats ----------

def test_list_one_level_folders_first(root, outside):
    (root / "b.txt").write_text("12345")
    (root / "A.txt").write_text("")
    (root / "drafts").mkdir()
    (root / "drafts" / "inner.txt").write_text("x")
    make_link(root / "zlink", outside)
    assert ws.list_files(root, ".") == {
        "entries": [
            {"name": "drafts", "type": "folder"},
            {"name": "A.txt", "type": "file", "size": 0},
            {"name": "b.txt", "type": "file", "size": 5},
            {"name": "zlink", "type": "link"},
        ],
        "total": 4,
        "truncated": False,
    }


def test_list_empty_and_truncated(root, monkeypatch):
    assert ws.list_files(root, ".")["entries"] == []
    monkeypatch.setattr(ws, "MAX_LIST_ENTRIES", 2)
    for name in "abc":
        (root / name).write_text("")
    result = ws.list_files(root, ".")
    assert len(result["entries"]) == 2 and result["total"] == 3 and result["truncated"]


def test_read_whole_file_keeps_newlines(root):
    (root / "a.txt").write_bytes("一\r\n二\n".encode())
    assert ws.read_file(root, "a.txt") == {"content": "一\r\n二\n", "truncated": False}


@pytest.mark.parametrize(("length", "truncated"), [(32000, False), (32001, True), (50000, True)])
def test_read_limit(root, length, truncated):
    (root / "a.txt").write_text("字" * length, encoding="utf-8")
    result = ws.read_file(root, "a.txt")
    assert len(result["content"]) == min(length, 32000)
    assert result["truncated"] is truncated


def test_read_binary_is_refused(root):
    (root / "a.png").write_bytes(b"\x89PNG\r\n\xff\xfe")
    with pytest.raises(WorkspaceError, match="UTF-8"):
        ws.read_file(root, "a.png")


@pytest.mark.parametrize(
    ("operation", "path", "reason"),
    [
        (ws.list_files, "a.txt", "不是文件夹"), (ws.list_files, "no", "不存在"),
        (ws.read_file, "d", "是文件夹"), (ws.read_file, "no", "不存在"), (ws.get_file_stats, "no", "不存在"),
    ],
)
def test_wrong_or_missing_target(root, operation, path, reason):
    (root / "a.txt").write_text("a")
    (root / "d").mkdir()
    with pytest.raises(WorkspaceError, match=reason):
        operation(root, path)


def test_stats_of_file(root):
    (root / "b.txt").write_bytes(b"x" * 4096)
    result = ws.get_file_stats(root, "b.txt")
    assert (result["type"], result["size"]) == ("file", 4096)
    assert set(result) == {"type", "size", "created", "modified"}
    assert result["modified"][10] == "T" and result["modified"][-6] in "+-"  # local time with offset


def test_stats_of_folder_ignores_linked_files(root, outside):
    (root / "d" / "sub").mkdir(parents=True)
    (root / "d" / "a").write_bytes(b"12")
    (root / "d" / "sub" / "b").write_bytes(b"345")
    make_link(root / "d" / "out", outside)
    result = ws.get_file_stats(root, "d")
    assert (result["type"], result["files"], result["size"]) == ("folder", 2, 5)


# ---------- search ----------

def test_search_names_and_content(root):
    (root / "TODO.md").write_text("nothing here")
    (root / "sub").mkdir()
    (root / "sub" / "notes.md").write_text("one\ntwo\nmy ToDo list\n")
    assert ws.search_files(root, "todo", ".") == {
        "results": [
            {"path": "sub/notes.md", "type": "file", "match": "content", "line": 3, "text": "my ToDo list"},
            {"path": "TODO.md", "type": "file", "match": "name"},
        ],
        "truncated": False,
    }


def test_search_only_below_the_given_folder(root):
    (root / "todo.txt").write_text("")
    (root / "sub").mkdir()
    assert ws.search_files(root, "todo", "sub")["results"] == []


def test_search_does_not_reach_linked_files(root, outside):
    make_link(root / "out", outside)
    assert ws.search_files(root, "todo", ".")["results"] == []
    assert ws.search_files(root, "secret", ".")["results"] == []


def test_search_skips_binary_and_large_content_but_matches_names(root, monkeypatch):
    monkeypatch.setattr(ws, "MAX_SEARCH_FILE_BYTES", 10)
    (root / "big-todo.txt").write_text("todo " * 10)
    (root / "bin-todo.dat").write_bytes(b"\xfftodo")
    assert [r["match"] for r in ws.search_files(root, "todo", ".")["results"]] == ["name", "name"]


def test_search_limit(root):
    (root / "a.txt").write_text("x\n" * 51)
    result = ws.search_files(root, "x", ".")
    # 1 name match ("a.txt") and 51 lines, cut at 50
    assert len(result["results"]) == 50 and result["truncated"]


def test_search_excerpt_is_short_and_contains_the_match(root):
    (root / "a.md").write_text("-" * 1000 + "needle" + "-" * 1000)
    [match] = ws.search_files(root, "needle", ".")["results"]
    assert len(match["text"]) <= 200 and "needle" in match["text"]


def test_empty_keyword(root):
    with pytest.raises(WorkspaceError, match="关键词"):
        ws.search_files(root, " ", ".")


# ---------- write ----------

def test_create_with_missing_parents(root):
    result = ws.write_file(root, "drafts/x/plan.md", "一\n二\r\n", overwrite=False)
    assert (root / "drafts/x/plan.md").read_bytes() == "一\n二\r\n".encode()
    assert result == {"action": "created", "size": 9}


def test_create_never_replaces_an_existing_file(root):
    (root / "a.txt").write_text("old")
    with pytest.raises(WorkspaceError, match="已存在"):
        ws.write_file(root, "a.txt", "new", overwrite=False)
    assert (root / "a.txt").read_text() == "old"


def test_overwrite_replaces_everything(root):
    (root / "a.txt").write_text("a much longer old text")
    assert ws.write_file(root, "a.txt", "new", overwrite=True)["action"] == "overwritten"
    assert (root / "a.txt").read_text() == "new"
    assert os.listdir(root) == ["a.txt"]


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_failed_overwrite_keeps_original_and_leaves_no_temp_file(root, monkeypatch, error):
    (root / "a.txt").write_text("old")

    def fail(*args):
        raise error

    monkeypatch.setattr(ws.os, "replace", fail)
    with pytest.raises(type(error)):
        ws.write_file(root, "a.txt", "new", overwrite=True)
    assert (root / "a.txt").read_text() == "old"
    assert os.listdir(root) == ["a.txt"]


@pytest.mark.parametrize("path", ["d", ".", "a.txt/b.txt"])
def test_write_to_impossible_target(root, path):
    (root / "d").mkdir()
    (root / "a.txt").write_text("a")
    with pytest.raises((WorkspaceError, OSError)):
        ws.write_file(root, path, "x", overwrite=False)
    assert sorted(os.listdir(root)) == ["a.txt", "d"]
    assert (root / "a.txt").read_text() == "a"


# ---------- delete ----------

def test_delete_file_and_folder(root):
    (root / "a.txt").write_text("a")
    (root / "d" / "sub").mkdir(parents=True)
    (root / "d" / "sub" / "b").write_text("b")
    ws.delete_file(root, "a.txt")
    ws.delete_file(root, "d")
    assert os.listdir(root) == []


def test_delete_folder_keeps_what_its_links_point_to(root, outside):
    (root / "d").mkdir()
    make_link(root / "d" / "out", outside)
    ws.delete_file(root, "d")
    assert not (root / "d").exists()
    assert (outside / "secret.txt").read_text() == "secret todo"


@pytest.mark.parametrize("path", [".", "./", "no", "../outside"])
def test_delete_refused(root, outside, path):
    (root / "a.txt").write_text("a")
    with pytest.raises(WorkspaceError):
        ws.delete_file(root, path)
    assert (root / "a.txt").exists() and (outside / "secret.txt").exists()


def test_partly_failed_folder_delete_says_so(root, monkeypatch):
    (root / "d").mkdir()

    def fail(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(ws.shutil, "rmtree", fail)
    with pytest.raises(WorkspaceError, match="可能只删除了一部分") as exc:
        ws.delete_file(root, "d")
    assert root.parent.name not in str(exc.value)
