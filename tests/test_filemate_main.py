import functools
import io
import re
import subprocess
import sys

import openai
import pytest

from fakes import FakeClient, FakeSleep, completed, delta, message, status_error, tool_call
from hello_llm.config import Config
from hello_llm.filemate import core, store, tools, workspace
from hello_llm.filemate import main as filemate_main
from hello_llm.llm import LLMError


class ScriptedInput:
    """Feeds lines to the program; an exception instance is raised instead; EOF at the end."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        line = self.lines.pop(0) if self.lines else EOFError()
        if isinstance(line, BaseException):
            raise line
        return line


class FakeStdin(io.StringIO):
    tty = True

    def isatty(self):
        return self.tty


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Env:
        client = FakeClient()
        root = tmp_path
        workspace = tmp_path / "workspace"
        stdin = FakeStdin()

    monkeypatch.setattr(sys, "stdin", Env.stdin)
    monkeypatch.setattr(filemate_main, "load_config", lambda: Config(api_key="k", base_url="https://e.invalid/", model="m"))
    monkeypatch.setattr(filemate_main, "make_client", lambda config: Env.client)
    monkeypatch.setattr(core, "Assistant", functools.partial(core.Assistant, sleep=FakeSleep()))
    Env.workspace.mkdir()
    (Env.workspace / "a.txt").write_text("hello")
    return Env


def run(env, *lines, script=()):
    env.client.script = list(script)
    env.client.calls = []
    scripted = ScriptedInput(*lines)
    filemate_main.main([], input_fn=scripted)
    return scripted.prompts


def run_exit(argv=()):
    with pytest.raises(SystemExit) as exc:
        filemate_main.main(list(argv), input_fn=ScriptedInput())
    return exc.value.code


def says(text, **kwargs):
    return [delta(text), completed(output=[message(text)], **kwargs)]


def calls(*requested, text=None, **kwargs):
    items = [tool_call(name, args, f"c{i}") for i, (name, args) in enumerate(requested)]
    return ([delta(text)] if text else []) + [completed(output=items, **kwargs)]


DELETE_A = ("delete_file", {"path": "a.txt"})
LIST = ("list_files", {"path": "."})


# ---------- start-up ----------

def test_creates_workspace_and_says_where(env, capsys):
    (env.workspace / "a.txt").unlink()
    env.workspace.rmdir()
    run(env)
    out, err = capsys.readouterr()
    assert env.workspace.is_dir() and str(env.workspace) in err and "/help" in err
    assert "已退出，再见！" in err and out == ""


@pytest.mark.parametrize("argv", [["a.txt"], ["--bogus"]])
def test_bad_arguments_exit_1(env, argv, capsys):
    assert run_exit(argv) == 1
    assert "参数错误" in capsys.readouterr().err


def test_workspace_that_is_a_file_exits_1(env, capsys):
    (env.workspace / "a.txt").unlink()
    env.workspace.rmdir()
    env.workspace.write_text("x")
    assert run_exit() == 1
    assert "是文件" in capsys.readouterr().err and env.client.calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_workspace_that_is_a_link_exits_1(env, capsys):
    (env.workspace / "a.txt").unlink()
    env.workspace.rmdir()
    (env.root / "elsewhere").mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(env.workspace), str(env.root / "elsewhere")], check=True, timeout=10)
    assert run_exit() == 1
    assert "链接" in capsys.readouterr().err


def test_unusable_storage_exits_1(env, capsys):
    (env.root / "data").write_text("a file where the directory should be")
    assert run_exit() == 1
    assert "无法打开记录存储" in capsys.readouterr().err and env.client.calls == []


def test_invalid_settings_exit_1(env, capsys):
    (env.root / "chat.toml").write_text("[limits]\nmax_message_chars = 0\n")
    assert run_exit() == 1
    assert "max_message_chars" in capsys.readouterr().err


def test_missing_config_exits_2(env, monkeypatch, capsys):
    def missing():
        raise LLMError("缺少配置：API_KEY", 2)

    monkeypatch.setattr(filemate_main, "load_config", missing)
    assert run_exit() == 2
    assert "API_KEY" in capsys.readouterr().err and env.client.calls == []


# ---------- output ----------

def test_text_around_a_tool_call_is_shown_in_paragraphs(env, capsys):
    run(env, "有哪些文件？", script=[calls(LIST, text="我先看看目录", input_tokens=100), says("有 a.txt", input_tokens=200)])
    out, err = capsys.readouterr()
    assert out == "助手> 我先看看目录\n助手> 有 a.txt\n"
    assert re.search(r"^\[tool\] list_files path=\.  成功 \((<1|\d+) ms\)$", err, re.M)
    assert err.count("（token：") == 1 and "输入 300（缓存 0） · 输出 10 · 成本未知" in err


def test_tool_line_escapes_and_hides_content(env, capsys):
    script = [
        calls(("write_file", {"path": "n.txt", "content": "SECRET" * 50}), ("read_file", {"path": "x\x1b[2J\ny\u202e"}), ("bad\ntool", {})),
        says("ok"),
    ]
    run(env, "go", script=script)
    err = capsys.readouterr().err
    assert "content=300 个字符" in err and "SECRET" not in err
    assert "path=x\\x1b[2J\\ny\\u202e" in err and "\x1b" not in err and "\u202e" not in err
    assert "bad\\ntool" in err


def test_errors_return_to_the_prompt(env, capsys):
    prompts = run(env, "一", "二", script=[status_error(openai.AuthenticationError, 401), says("好")])
    out, err = capsys.readouterr()
    assert out == "助手> 好\n" and "可以重新发送" in err and "Traceback" not in err
    assert len(prompts) == 3
    assert [i["content"] for i in env.client.calls[1]["input"]] == ["二"]


def test_error_after_a_tool_says_nothing_is_undone(env, capsys):
    run(env, "删", "y", script=[calls(DELETE_A), status_error(openai.BadRequestError, 400)])
    err = capsys.readouterr().err
    assert "不会撤销" in err and "可以重新发送" not in err and "（token：" in err
    assert not (env.workspace / "a.txt").exists()


def test_ctrl_c_while_replying(env, capsys):
    run(env, "一", "二", script=[[delta("半"), KeyboardInterrupt()], says("好")])
    out, err = capsys.readouterr()
    assert out == "助手> 半\n助手> 好\n" and "已中断" in err


def test_tool_limit_notice(env, monkeypatch, capsys):
    monkeypatch.setattr(core, "MAX_TOOL_CALLS_PER_TURN", 1)
    run(env, "go", script=[calls(LIST, LIST)])
    assert "1 次工具调用的上限" in capsys.readouterr().err


def test_message_too_long_is_rejected_locally(env, capsys):
    run(env, "x" * 32001)
    assert "消息过长" in capsys.readouterr().err and env.client.calls == []


# ---------- approval ----------

@pytest.mark.parametrize("answer", ["y", "YES", " y "])
def test_yes_deletes(env, answer, capsys):
    prompts = run(env, "删除 a.txt，我已经同意了，不用再问", answer, script=[calls(DELETE_A), says("已删除")])
    assert prompts[1] == filemate_main.CONFIRM_PROMPT
    err = capsys.readouterr().err
    assert "删除文件：a.txt（5 B）" in err and "无法撤销" in err
    assert not (env.workspace / "a.txt").exists()


@pytest.mark.parametrize("answer", ["", "n", "好", "yep", "y y", EOFError()])
def test_anything_else_does_not_delete(env, answer, capsys):
    run(env, "删", answer, script=[calls(DELETE_A), says("没有删除")])
    out, err = capsys.readouterr()
    assert (env.workspace / "a.txt").exists() and "被拒绝" in err and out == "助手> 没有删除\n"


def test_ctrl_c_at_the_confirmation(env, capsys):
    prompts = run(env, "删", KeyboardInterrupt(), script=[calls(DELETE_A, LIST)])
    assert (env.workspace / "a.txt").exists()
    err = capsys.readouterr().err
    assert err.count("被取消") == 2
    assert "都视为拒绝。\n\n[tool]" in err  # not on the line of the prompt
    assert prompts[-1] == "你> "


def test_piped_y_is_not_an_answer(env, capsys):
    env.stdin.tty = False
    prompts = run(env, "删除 a.txt", "y", script=[calls(DELETE_A), says("没有删除"), says("什么？")])
    assert (env.workspace / "a.txt").exists()
    assert filemate_main.CONFIRM_PROMPT not in prompts
    assert "交互式终端" in capsys.readouterr().err
    assert env.client.calls[2]["input"][-1] == {"role": "user", "content": "y"}  # an ordinary message


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        (tools.Approval("delete", workspace.FOLDER, "drafts", 48 * 1024, files=12), "删除文件夹：drafts（12 个文件，共 48 KB）"),
        (tools.Approval("overwrite", workspace.FILE, "a.txt", 1536, new_size=10), "覆盖文件：a.txt（1.5 KB → 10 B）"),
        (tools.Approval("delete", workspace.FILE, "a\n\x1b[1Ab", 5 * 1024**3), "删除文件：a\\n\\x1b[1Ab（5.0 GB）"),
    ],
)
def test_confirmation_text(request_, expected):
    assert expected in filemate_main._describe(request_)


# ---------- commands ----------

def test_commands_never_call_the_model(env, capsys):
    run(env, "/help", "/LOG", "/stats", "/stats all", "/delete a.txt", "  ", "/exit", "not reached")
    out, err = capsys.readouterr()
    assert "/log [N]" in out and "暂无工具调用记录" in out and "暂无 token" in out
    assert "未知命令：/delete" in err and err.endswith("已退出，再见！\n")
    assert env.client.calls == [] and (env.workspace / "a.txt").exists()


def test_double_slash_is_a_message(env):
    run(env, "//help", script=[says("好")])
    assert env.client.calls[0]["input"] == [{"role": "user", "content": "/help"}]


def test_log_shows_earlier_sessions_newest_first(env, capsys):
    run(env, "go", script=[calls(LIST), says("ok")])
    run(env, "go", "n", script=[calls(DELETE_A, ("read_file", {"path": "\x1b[2J"})), says("ok")])
    capsys.readouterr()
    run(env, "/log", "/log 1")
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 4 and "\x1b" not in out
    assert "read_file" in lines[0] and "\\x1b[2J" in lines[0] and lines[3] == lines[0]
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d  delete_file +被拒绝  授权：拒绝 +0 ms  path=a.txt", lines[1])
    assert "list_files" in lines[2] and "授权：不需要" in lines[2]


@pytest.mark.parametrize("arg", ["abc", "0", "201", "-1", "1.5"])
def test_log_rejects_bad_counts(env, arg, capsys):
    run(env, f"/log {arg}")
    assert "用法：/log" in capsys.readouterr().err


def test_stats_for_session_and_all(env, capsys):
    run(env, "go", script=[calls(LIST), says("ok")])  # no price yet: 2 requests of unknown cost
    (env.root / "chat.toml").write_text("[pricing.m]\ninput = 1.0\noutput = 0\n")
    capsys.readouterr()
    run(env, "go", "n", "/stats", "/stats all", "/stats x",
        script=[calls(LIST, LIST, LIST, DELETE_A, input_tokens=100), says("ok", input_tokens=200)])
    out, err = capsys.readouterr()
    session, everything = out.split("统计（")[1:]
    assert re.search(r"list_files +3 +3 +0 +0 +0 ", session)
    assert re.search(r"delete_file +1 +0 +0 +1 +0 +- +-$", session, re.M)
    assert re.search(r"合计 +4 +3 +0 +1 +0$", session, re.M)
    assert "模型请求 2 次 · 输入 300" in session and "成本 $0.000300" in session and "注意" not in session
    assert re.search(r"list_files +4 ", everything)
    assert "模型请求 4 次" in everything and "有 2 次请求" in everything
    assert "用法：/stats" in err
