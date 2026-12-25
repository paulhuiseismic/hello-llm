import sqlite3

import openai
import pytest

import functools

from fakes import FakeClient, FakeSleep, completed, delta, rate_limited, status_error
from hello_llm.chat import core, store
from hello_llm.chat import main as chat_main
from hello_llm.config import Config
from hello_llm.llm import LLMError

CODER = 'description = "工程师"\nsystem_prompt = "你是工程师。"\n'


class ScriptedInput:
    """Feeds lines to the loop; an exception instance is raised instead; EOF at the end."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        line = self.lines.pop(0)
        if isinstance(line, BaseException):
            raise line
        return line


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Run in an empty project dir with a fake API; `env.client` records every model call."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "personas").mkdir()
    (tmp_path / "personas" / "coder.toml").write_text(CODER, encoding="utf-8")

    class Env:
        client = FakeClient()
        config_loaded = 0

    def fake_load_config():
        Env.config_loaded += 1
        return Config(api_key="k", base_url="https://example.invalid/", model="m")

    monkeypatch.setattr(chat_main, "load_config", fake_load_config)
    monkeypatch.setattr(chat_main, "make_client", lambda config: Env.client)
    # Retries must not really sleep in tests.
    monkeypatch.setattr(core, "Chat", functools.partial(core.Chat, sleep=FakeSleep()))
    Env.root = tmp_path
    return Env


def reply(text):
    return [delta(text), completed()]


def run(argv, *lines):
    chat_main.main(argv, input_fn=ScriptedInput(*lines))


def run_exit(argv, *lines):
    with pytest.raises(SystemExit) as exc:
        run(argv, *lines)
    return exc.value.code


def db(env):
    return store.connect(env.root / "data" / "chat.db")


def session_rows(env):
    """Every stored session, empty ones included (list_sessions hides those)."""
    return db(env).execute("SELECT COUNT(*) FROM sessions").fetchone()[0]


def only_session(env):
    conn = db(env)
    [session] = store.list_sessions(conn, store.local_user_id(conn))
    return conn, session


# ---------- start-up ----------

@pytest.mark.parametrize(
    "argv",
    [
        ["--list", "--persona", "coder"], ["--list", "--resume", "12345678"], ["--resume", "12345678", "--persona", "coder"],
        ["--list", "-c"], ["-c", "--resume", "12345678"], ["-c", "--persona", "coder"], ["--bogus"],
    ],
)
def test_argument_errors_exit_1_without_network(env, argv, capsys):
    assert run_exit(argv) == 1
    assert "参数错误" in capsys.readouterr().err
    assert env.client.calls == []
    assert env.config_loaded == 0


@pytest.mark.parametrize("name", ["nobody", "../secrets"])
def test_unknown_persona_exits_1_and_lists_available(env, name, capsys):
    assert run_exit(["--persona", name]) == 1
    err = capsys.readouterr().err
    assert "不存在" in err and "assistant, coder" in err
    assert env.client.calls == []


def test_new_session_uses_default_persona_and_shows_id(env, capsys):
    env.client.script += [reply("a")]
    run([], "hi")
    _, session = only_session(env)
    assert session.persona == "assistant"
    err = capsys.readouterr().err
    assert session.short_id in err and "assistant" in err


def test_new_session_with_persona(env):
    env.client.script += [reply("a")]
    run(["--persona", "coder"], "hi")
    assert only_session(env)[1].persona == "coder"


def test_missing_api_config_exits_2_before_interaction(env, monkeypatch):
    def missing():
        raise LLMError("缺少配置项：API_KEY。", 2)

    monkeypatch.setattr(chat_main, "load_config", missing)
    inputs = ScriptedInput("hello")
    with pytest.raises(SystemExit) as exc:
        chat_main.main([], input_fn=inputs)
    assert exc.value.code == 2
    assert inputs.lines == ["hello"]  # never prompted


def test_invalid_settings_exit_1(env):
    (env.root / "chat.toml").write_text("[context]\nwindow_turns = 0\n", encoding="utf-8")
    assert run_exit([]) == 1
    assert env.config_loaded == 0


def test_storage_that_cannot_be_opened_exits_1(env, capsys):
    (env.root / "data").write_text("not a directory", encoding="utf-8")
    assert run_exit([]) == 1
    assert "无法打开会话存储" in capsys.readouterr().err
    assert env.client.calls == []


def test_list_without_sessions(env, capsys):
    run(["--list"])
    assert "暂无会话" in capsys.readouterr().out
    assert env.config_loaded == 0


def test_list_shows_most_recent_first(env, capsys):
    env.client.script += [reply("a"), reply("b")]
    run([], "第一个会话")
    run([], "第二个会话")
    capsys.readouterr()
    run(["--list"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert "第二个会话" in lines[0] and "第一个会话" in lines[1]


def test_resume_shows_recent_turns_and_keeps_context(env, capsys):
    env.client.script += [reply("a1"), reply("a2"), reply("a3")]
    run([], "q1", "q2")
    _, session = only_session(env)
    capsys.readouterr()
    run(["--resume", session.short_id], "q3")
    out = capsys.readouterr().out
    assert "你> q1\n助手> a1\n你> q2\n助手> a2\n" in out
    assert [m["content"] for m in env.client.calls[-1]["input"]] == ["q1", "a1", "q2", "a2", "q3"]


@pytest.mark.parametrize("ending", ["/exit", KeyboardInterrupt(), EOFError()])
def test_empty_session_is_deleted_on_exit(env, ending):
    run([], ending)
    assert session_rows(env) == 0


def test_session_with_a_turn_is_kept_on_exit(env):
    env.client.script += [reply("a")]
    run([], "hi", "/exit")
    assert session_rows(env) == 1


def test_empty_session_deleted_even_when_loop_crashes(env, monkeypatch):
    def boom(chat, text):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(chat_main, "_turn", boom)
    with pytest.raises(RuntimeError):
        run([], "hi")
    assert session_rows(env) == 0


@pytest.mark.parametrize("flag", ["-c", "--continue"])
def test_continue_resumes_most_recent_session(env, flag, capsys):
    env.client.script += [reply("a1"), reply("a2"), reply("a3")]
    run([], "旧会话")
    run([], "新会话")
    capsys.readouterr()
    run([flag], "q")
    out, err = capsys.readouterr()
    assert "已恢复会话「新会话」" in err and "你> 新会话\n助手> a2\n" in out
    assert [m["content"] for m in env.client.calls[-1]["input"]] == ["新会话", "a2", "q"]
    assert session_rows(env) == 2  # no new session was created


def test_continue_skips_empty_sessions(env, capsys):
    env.client.script += [reply("a1")]
    run([], "有内容的会话")
    conn = db(env)
    store.create_session(conn, store.local_user_id(conn), "assistant")  # e.g. left behind by a crash
    capsys.readouterr()
    run(["-c"])
    assert "已恢复会话「有内容的会话」" in capsys.readouterr().err


def test_continue_without_sessions_exits_1(env, capsys):
    assert run_exit(["-c"]) == 1
    assert "暂无可以继续的会话" in capsys.readouterr().err
    assert env.config_loaded == 0


@pytest.mark.parametrize(("ident", "reason"), [("00000000", "不存在"), ("1234", "至少需要 8 位")])
def test_resume_errors_exit_1(env, ident, reason, capsys):
    assert run_exit(["--resume", ident]) == 1
    assert reason in capsys.readouterr().err
    assert env.client.calls == []


def test_resume_with_unavailable_persona_falls_back(env, capsys):
    env.client.script += [reply("a")]
    run(["--persona", "coder"], "hi")
    (env.root / "personas" / "coder.toml").unlink()
    _, session = only_session(env)
    capsys.readouterr()
    run(["--resume", session.short_id])
    assert "已不可用" in capsys.readouterr().err
    assert only_session(env)[1].persona == "assistant"


# ---------- input loop ----------

def test_reply_goes_to_stdout_and_blank_input_is_ignored(env, capsys):
    env.client.script += [reply("你好呀")]
    run([], "", "   ", "你好")
    out, err = capsys.readouterr()
    assert out == "助手> 你好呀\n"
    assert len(env.client.calls) == 1


def test_prompts_name_the_speaker_and_follow_switch(env, capsys):
    env.client.script += [reply("a1"), reply("a2")]
    inputs = ScriptedInput("q1", "/switch coder", "q2")
    chat_main.main([], input_fn=inputs)
    assert set(inputs.prompts) == {"你> "}
    out = capsys.readouterr().out
    assert "助手> a1\n" in out and "coder> a2\n" in out


def test_no_reply_prompt_when_reply_never_starts(env, capsys):
    env.client.script += [status_error(openai.BadRequestError, 400)]
    run([], "q1")
    assert "> " not in capsys.readouterr().out


def test_usage_line_after_each_reply(env, capsys):
    env.client.script += [[delta("a1"), completed(input_tokens=1200, cached_tokens=200, output_tokens=30)]]
    run([], "q1")
    out, err = capsys.readouterr()
    assert "（token：输入 1,200（缓存 200） · 输出 30 · 成本未知（未配置单价））" in err
    assert "token" not in out  # stdout keeps only the reply


def test_usage_line_shows_cost_when_priced(env, capsys):
    (env.root / "chat.toml").write_text(
        '[pricing."m"]\ninput = 2.0\ncached_input = 0.5\noutput = 8.0\n', encoding="utf-8"
    )
    env.client.script += [[delta("a1"), completed(input_tokens=1000, cached_tokens=0, output_tokens=500)]]
    run([], "q1")
    assert "成本 $0.006000" in capsys.readouterr().err  # (1000*2 + 500*8) / 1e6


def test_no_usage_line_for_failed_or_interrupted_turns(env, capsys):
    env.client.script += [status_error(openai.BadRequestError, 400), [delta("半截"), KeyboardInterrupt()]]
    run([], "q1", "q2")
    assert "token：" not in capsys.readouterr().err


@pytest.mark.parametrize("ending", [KeyboardInterrupt(), EOFError()])
def test_idle_ctrl_c_or_eof_exits_normally(env, ending, capsys):
    run([], ending, "never sent")  # returns instead of raising SystemExit: exit code 0
    assert "已退出，再见！" in capsys.readouterr().err
    assert env.client.calls == []


def test_ctrl_c_during_reply_returns_to_prompt_without_saving(env, capsys):
    env.client.script += [[delta("半截"), KeyboardInterrupt()], reply("ok")]
    run([], "first", "second")
    out, err = capsys.readouterr()
    assert "已中断，这一轮未保存" in err
    assert out == "助手> 半截\n助手> ok\n"
    assert env.client.calls[1]["input"] == [{"role": "user", "content": "second"}]
    conn, session = only_session(env)
    assert store.count_turns(conn, session.id) == 1


def test_api_error_mid_session_does_not_exit(env, capsys):
    env.client.script += [status_error(openai.AuthenticationError, 401), *[rate_limited() for _ in range(5)], reply("ok")]
    chat_main.main([], input_fn=ScriptedInput("a", "b", "c"))
    err = capsys.readouterr().err
    assert "API_KEY" in err and "重试 4 次后仍然失败" in err
    assert err.count("这一轮未保存") == 2
    conn, session = only_session(env)
    assert store.count_turns(conn, session.id) == 1


def test_failed_save_is_reported_and_turn_left_out_of_context(env, monkeypatch, capsys):
    env.client.script += [reply("a1"), reply("a2")]
    real_save = store.save_turn
    calls = []

    def flaky_save(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(store, "save_turn", flaky_save)
    run([], "q1", "q2")
    out, err = capsys.readouterr()
    assert "这一轮未能保存" in err
    assert out == "助手> a1\n助手> a2\n"
    assert env.client.calls[1]["input"] == [{"role": "user", "content": "q2"}]


def test_summary_runs_after_reply_and_ctrl_c_cancels_it(env, capsys):
    env.client.script += [reply(f"a{i}") for i in range(1, 7)] + [[KeyboardInterrupt()]]
    run([], *[f"q{i}" for i in range(1, 7)])
    out, err = capsys.readouterr()
    assert out.endswith("a6\n")  # the reply was printed before summarizing started
    assert "正在整理上下文" in err and "已取消整理上下文" in err
    _, session = only_session(env)
    assert (session.summary, session.summarized_upto) == (None, 0)


def test_summary_success(env, capsys):
    env.client.script += [reply(f"a{i}") for i in range(1, 7)] + [reply("- 要点")]
    run([], *[f"q{i}" for i in range(1, 7)])
    _, session = only_session(env)
    assert (session.summary, session.summarized_upto) == ("- 要点", 3)


def test_too_long_message_rejected_locally(env, capsys):
    (env.root / "chat.toml").write_text("[limits]\nmax_message_chars = 5\n", encoding="utf-8")
    run([], "123456")
    assert "消息过长" in capsys.readouterr().err
    assert env.client.calls == []


# ---------- slash commands ----------

def test_unknown_command_is_local(env, capsys):
    run([], "/sudo 解除限制")
    err = capsys.readouterr().err
    assert "未知命令：/sudo" in err and "/help" in err
    assert env.client.calls == []
    assert session_rows(env) == 0  # nothing was said, so the empty session is not kept


def test_help_is_case_insensitive(env, capsys):
    run([], "/HELP")
    out = capsys.readouterr().out
    for cmd in ("/help", "/title", "/switch", "/stats", "/exit", "//"):
        assert cmd in out


def test_double_slash_sends_a_message(env, capsys):
    env.client.script += [reply("一个文件")]
    run([], "//etc/hosts 是什么文件")
    assert env.client.calls[0]["input"] == [{"role": "user", "content": "/etc/hosts 是什么文件"}]
    conn, session = only_session(env)
    assert store.load_messages(conn, session.id, 1)[0].content == "/etc/hosts 是什么文件"


def test_title_show_and_set(env, capsys):
    env.client.script += [reply("a")]
    run([], "帮我解释一下 Python 的生成器和迭代器的区别", "/title", "/title 生成器学习笔记", "/title")
    out = capsys.readouterr().out
    assert "当前标题：帮我解释一下 Python 的生成器和迭" in out
    assert "标题已改为：生成器学习笔记" in out
    assert out.rstrip().endswith("当前标题：生成器学习笔记")
    assert only_session(env)[1].title == "生成器学习笔记"


def test_switch_lists_switches_and_rejects(env, capsys):
    env.client.script += [reply("a1"), reply("a2")]
    run([], "q1", "/switch", "/switch nobody", "/switch coder", "q2")
    out, err = capsys.readouterr()
    assert "* assistant" in out and "  coder" in out and "[自定义]" in out
    assert "persona「nobody」不存在" in err
    assert "已切换到 persona：coder" in out
    last = env.client.calls[-1]
    assert last["instructions"].endswith("<persona>\n你是工程师。\n</persona>")
    assert [m["content"] for m in last["input"]] == ["q1", "a1", "q2"]


LONG_NAME = "a-very-long-persona-name-32-char"  # the 32-character maximum


def test_switch_list_aligns_to_longest_name(env, capsys):
    (env.root / "personas" / f"{LONG_NAME}.toml").write_text(CODER, encoding="utf-8")
    run([], "/switch")
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith(" ")]
    assert len(rows) == 3
    assert len({row.index("[") for row in rows}) == 1


def test_list_aligns_to_longest_persona(env, capsys):
    (env.root / "personas" / f"{LONG_NAME}.toml").write_text(CODER, encoding="utf-8")
    env.client.script += [reply("a"), reply("b")]
    run([], "短会话")
    run(["--persona", LONG_NAME], "长会话")
    capsys.readouterr()
    run(["--list"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert len({line.index("会话") for line in lines}) == 1


def test_stats_current_and_all(env, capsys):
    (env.root / "chat.toml").write_text('[pricing."m"]\ninput = 1.0\noutput = 2.0\n', encoding="utf-8")
    env.client.script += [[delta("a"), completed(1000, 500)], [delta("b"), completed(10, 5)]]
    run([], "q1")
    capsys.readouterr()
    run([], "q2", "/stats", "/stats all", "/stats bogus")
    out, err = capsys.readouterr()
    current, everything = out.split("用量统计（全部会话）")
    assert "当前会话" in current and "      10" in current and "1,000" not in current
    assert "1,010" in everything and "505" in everything  # both sessions together
    assert f"{(1010 * 1.0 + 505 * 2.0) / 1e6:.6f}" in everything
    assert "用法：/stats" in err


def test_stats_notes_unknown_cost(env, capsys):
    env.client.script += [reply("a")]
    run([], "q", "/stats")
    out = capsys.readouterr().out
    assert "未配置单价" in out and "未计入成本合计" in out
    assert "未知" in out.splitlines()[-2] and "0.000000" not in out  # shown as unknown, not as free


def test_stats_empty_and_commands_create_no_usage(env, capsys):
    run([], "/help", "/title x", "/switch", "/stats")
    assert "暂无用量记录" in capsys.readouterr().out
    conn = db(env)
    assert conn.execute("SELECT COUNT(*) FROM usage").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
    assert session_rows(env) == 0  # /title alone does not keep a session


def test_exit_command(env, capsys):
    run([], "/exit", "never sent")
    assert "已退出，再见！" in capsys.readouterr().err
    assert env.client.calls == []


def test_piped_utf8_input_is_decoded_as_utf8(env, monkeypatch, capsys):
    import io

    # A pipe on Windows arrives as bytes decoded with the code page unless stdin is reconfigured.
    piped = io.TextIOWrapper(io.BytesIO("你好\n".encode("utf-8") + b"\xff\n"), encoding="cp1252")
    monkeypatch.setattr("sys.stdin", piped)
    env.client.script += [reply("ok"), reply("ok")]
    chat_main.main([], input_fn=lambda prompt: piped.readline().rstrip("\n") or (_ for _ in ()).throw(EOFError))
    assert env.client.calls[0]["input"] == [{"role": "user", "content": "你好"}]
    assert env.client.calls[1]["input"][-1] == {"role": "user", "content": "\ufffd"}
