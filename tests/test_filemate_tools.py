import json

import pytest

from hello_llm.filemate import tools
from hello_llm.filemate.workspace import WorkspaceError


@pytest.fixture
def root(tmp_path):
    path = (tmp_path / "workspace").resolve()
    (path / "d").mkdir(parents=True)
    (path / "a.txt").write_text("12345")
    (path / "d" / "b.txt").write_text("123")
    return path


def test_definitions_are_strict_and_offer_no_approval_argument():
    assert list(tools.PARAMETERS) == [
        "list_files", "read_file", "write_file", "delete_file", "search_files", "get_file_stats",
    ]
    for tool in tools.TOOLS:
        assert tool["strict"] is True and tool["parameters"]["additionalProperties"] is False
        assert set(tool["parameters"]["properties"]) == set(tool["parameters"]["required"])
    assert {key for keys in tools.PARAMETERS.values() for key in keys} == {"path", "content", "keyword"}


@pytest.mark.parametrize(
    ("name", "raw", "reason"),
    [
        ("move_file", "{}", "未知工具：move_file.*list_files"),
        ("read_file", '{"path": ', "JSON"),
        ("read_file", '["a.txt"]', "JSON 对象"),
        ("read_file", "{}", "缺少 path"),
        ("read_file", '{"path": 3}', "必须是字符串"),
        ("delete_file", '{"path": "a.txt", "confirmed": true}', "多余的参数 confirmed"),
        ("read_file", '{"path": "\\ud800"}', "无效字符"),
    ],
)
def test_bad_calls_are_refused(name, raw, reason):
    with pytest.raises(WorkspaceError, match=reason):
        tools.parse_arguments(name, raw)


def test_valid_arguments():
    assert tools.parse_arguments("search_files", '{"keyword": "x", "path": "."}') == {"keyword": "x", "path": "."}


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("list_files", {"path": "."}), ("read_file", {"path": "a.txt"}), ("get_file_stats", {"path": "a.txt"}),
        ("search_files", {"keyword": "a", "path": "."}), ("write_file", {"path": "new.txt", "content": "x"}),
    ],
)
def test_no_approval_needed(root, name, args):
    assert tools.needed_approval(root, name, args) is None


def test_approval_describes_the_real_target(root):
    ask = lambda name, **args: tools.needed_approval(root, name, args)
    assert ask("delete_file", path="./a.txt") == tools.Approval("delete", "file", "a.txt", 5)
    assert ask("delete_file", path="d") == tools.Approval("delete", "folder", "d", 3, files=1)
    assert ask("write_file", path="a.txt", content="一") == tools.Approval("overwrite", "file", "a.txt", 5, new_size=3)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("delete_file", {"path": "."}), ("delete_file", {"path": "no"}), ("delete_file", {"path": "../x"}),
        ("write_file", {"path": "d", "content": ""}), ("write_file", {"path": "../x", "content": ""}),
    ],
)
def test_impossible_calls_fail_before_asking(root, name, args):
    with pytest.raises(WorkspaceError):
        tools.needed_approval(root, name, args)


def test_execute_dispatches_every_tool(root):
    run = lambda name, approved=False, **args: tools.execute(root, name, args, approved=approved)
    assert run("list_files", path=".")["total"] == 2
    assert run("read_file", path="a.txt")["content"] == "12345"
    assert run("get_file_stats", path="a.txt")["size"] == 5
    assert run("search_files", keyword="b.t", path=".")["results"][0]["path"] == "d/b.txt"
    assert run("write_file", path="n.txt", content="n")["action"] == "created"
    assert run("write_file", approved=True, path="n.txt", content="m")["action"] == "overwritten"
    assert run("delete_file", approved=True, path="n.txt")["action"] == "deleted"


@pytest.mark.parametrize(("name", "args"), [("delete_file", {"path": "a.txt"}), ("write_file", {"path": "a.txt", "content": ""})])
def test_execute_refuses_destructive_calls_without_approval(root, name, args):
    with pytest.raises(WorkspaceError):
        tools.execute(root, name, args, approved=False)
    assert (root / "a.txt").read_text() == "12345"


def test_system_errors_do_not_reveal_the_absolute_path(root):
    for error in (PermissionError(13, "Permission denied", str(root / "a.txt")), OSError(28, "No space left", str(root))):
        # Compare one folder name: Windows doubles the backslashes inside str(error).
        assert root.parent.name in str(error)
        assert root.parent.name not in tools.error_text(error)
    assert "没有权限" in tools.error_text(PermissionError(13, "x"))
    assert json.dumps(tools.error_text(OSError()))  # no strerror: still a usable text
