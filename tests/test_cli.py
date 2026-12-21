import pytest

from hello_llm import cli
from hello_llm.config import Config
from hello_llm.llm import LLMError


def wrap(text, args):
    return f"<x>{text}</x>"


def add_lang(parser):
    parser.add_argument("--lang", choices=["aa", "bb"], default=None)


@pytest.fixture
def fakes(monkeypatch):
    """Replace prompt loading, config, client and the LLM call; record what was called."""
    state = {"calls": [], "pieces": ["Hel", "lo"], "error": None}

    def fake_stream_text(system, user, *, model, client):
        state["calls"].append(("stream_text", system, user, model))
        for piece in state["pieces"]:
            yield piece
        if state["error"] is not None:
            raise state["error"]

    def fake_load_config():
        state["calls"].append(("load_config",))
        return Config(api_key="k", base_url="https://example.invalid/", model="m")

    monkeypatch.setattr(cli, "load_prompt", lambda name: f"PROMPT[{name}]")
    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(cli, "make_client", lambda config: object())
    monkeypatch.setattr(cli, "stream_text", fake_stream_text)
    return state


def run(argv, build=wrap, add_arguments=None):
    with pytest.raises(SystemExit) as exc:
        cli.run_task("demo", build, argv, add_arguments=add_arguments)
        raise SystemExit(0)
    return exc.value.code


@pytest.fixture
def article(tmp_path):
    path = tmp_path / "article.md"
    path.write_text("正文内容", encoding="utf-8")
    return path


# ---------- arguments ----------

@pytest.mark.parametrize("argv", [[], ["a.md", "b.md"]], ids=["none", "two"])
def test_wrong_argument_count_exits_1(fakes, argv, capsys):
    assert run(argv) == 1
    assert "usage" in capsys.readouterr().err
    assert fakes["calls"] == []


# ---------- input file ----------

def test_missing_file(fakes, tmp_path, capsys):
    assert run([str(tmp_path / "nope.md")]) == 1
    assert "文件不存在" in capsys.readouterr().err
    assert fakes["calls"] == []


def test_directory(fakes, tmp_path, capsys):
    assert run([str(tmp_path)]) == 1
    assert "不是文件" in capsys.readouterr().err
    assert fakes["calls"] == []


@pytest.mark.parametrize("content", ["", "  \n\t\n"], ids=["empty", "whitespace"])
def test_empty_file(fakes, tmp_path, content, capsys):
    path = tmp_path / "empty.md"
    path.write_text(content, encoding="utf-8")
    assert run([str(path)]) == 1
    assert "文件为空" in capsys.readouterr().err
    assert fakes["calls"] == []


def test_non_utf8_file(fakes, tmp_path, capsys):
    path = tmp_path / "gbk.md"
    path.write_bytes("中文内容".encode("gbk"))
    assert run([str(path)]) == 1
    assert "UTF-8" in capsys.readouterr().err
    assert fakes["calls"] == []


def test_txt_extension_is_accepted(fakes, tmp_path):
    path = tmp_path / "article.txt"
    path.write_text("plain text", encoding="utf-8")
    assert run([str(path)]) == 0
    assert fakes["calls"][-1][2] == "<x>plain text</x>"


def test_utf8_bom_is_stripped(fakes, tmp_path):
    path = tmp_path / "bom.md"
    path.write_bytes("\ufeffhello".encode("utf-8"))
    assert run([str(path)]) == 0
    assert fakes["calls"][-1][2] == "<x>hello</x>"


# ---------- wiring and output ----------

def test_passes_prompt_and_built_message_to_stream_text(fakes, article):
    assert run([str(article)]) == 0
    assert fakes["calls"] == [("load_config",), ("stream_text", "PROMPT[demo]", "<x>正文内容</x>", "m")]


def test_deltas_go_to_stdout_status_to_stderr(fakes, article, capsys):
    assert run([str(article)]) == 0
    out, err = capsys.readouterr()
    assert out == "Hello\n"
    assert err == ""


def test_llm_error_exit_code_and_message_on_stderr(fakes, article, capsys):
    fakes["pieces"] = []
    fakes["error"] = LLMError("重试 4 次后仍然失败", 3)
    assert run([str(article)]) == 3
    out, err = capsys.readouterr()
    assert out == ""
    assert "重试 4 次后仍然失败" in err


def test_partial_output_kept_on_incomplete_stream(fakes, article, capsys):
    fakes["pieces"] = ["partial"]
    fakes["error"] = LLMError("输出不完整", 4)
    assert run([str(article)]) == 4
    out, err = capsys.readouterr()
    assert out == "partial\n"
    assert "输出不完整" in err


def test_keyboard_interrupt_exits_130_without_traceback(fakes, article, capsys):
    fakes["pieces"] = ["a"]
    fakes["error"] = KeyboardInterrupt()
    assert run([str(article)]) == 130
    assert "Traceback" not in capsys.readouterr().err


# ---------- task options (add_arguments) ----------

def test_declared_option_reaches_build_user_message(fakes, article):
    seen = {}

    def build(text, args):
        seen["lang"] = args.lang
        return f"<x>{text}</x>"

    assert run([str(article), "--lang", "bb"], build=build, add_arguments=add_lang) == 0
    assert seen == {"lang": "bb"}


def test_option_default_when_not_given(fakes, article):
    seen = {}

    def build(text, args):
        seen["lang"] = args.lang
        return "msg"

    assert run([str(article)], build=build, add_arguments=add_lang) == 0
    assert seen == {"lang": None}


def test_invalid_choice_exits_1_before_any_work(fakes, tmp_path, capsys):
    # The file does not even exist: option validation must happen first.
    assert run([str(tmp_path / "missing.md"), "--lang", "zz"], add_arguments=add_lang) == 1
    err = capsys.readouterr().err
    assert "'aa'" in err and "'bb'" in err
    assert "文件不存在" not in err
    assert fakes["calls"] == []


def test_undeclared_option_exits_1(fakes, article):
    assert run([str(article), "--lang", "aa"]) == 1
    assert fakes["calls"] == []


def test_help_exits_0_and_lists_options(fakes, capsys):
    assert run(["--help"], add_arguments=add_lang) == 0
    out = capsys.readouterr().out
    assert "path" in out and "--lang" in out and "aa" in out
