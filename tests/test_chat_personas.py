import pytest

from hello_llm.chat.personas import (
    DEFAULT_PERSONA,
    SOURCE_BUILTIN,
    SOURCE_CUSTOM,
    is_valid_name,
    load_personas,
)

VALID = 'description = "写代码的助手"\nsystem_prompt = "你是一名资深工程师。"\n'


@pytest.fixture
def warnings():
    return []


def write(directory, name, text):
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(text, encoding="utf-8")


def test_builtin_assistant_without_user_dir(tmp_path, warnings):
    personas = load_personas(tmp_path / "personas", warnings.append)
    assert list(personas) == [DEFAULT_PERSONA]
    assert personas[DEFAULT_PERSONA].source == SOURCE_BUILTIN
    assert personas[DEFAULT_PERSONA].system_prompt
    assert warnings == []


def test_user_persona_is_added(tmp_path, warnings):
    write(tmp_path, "coder.toml", VALID)
    personas = load_personas(tmp_path, warnings.append)
    assert personas["coder"].description == "写代码的助手"
    assert personas["coder"].source == SOURCE_CUSTOM


def test_valid_user_file_overrides_builtin(tmp_path, warnings):
    write(tmp_path, "assistant.toml", VALID)
    personas = load_personas(tmp_path, warnings.append)
    assert personas[DEFAULT_PERSONA].source == SOURCE_CUSTOM
    assert personas[DEFAULT_PERSONA].system_prompt == "你是一名资深工程师。"


def test_invalid_override_falls_back_to_builtin(tmp_path, warnings):
    write(tmp_path, "assistant.toml", 'description = "x"\n')
    personas = load_personas(tmp_path, warnings.append)
    assert personas[DEFAULT_PERSONA].source == SOURCE_BUILTIN
    assert len(warnings) == 1 and "assistant.toml" in warnings[0]


@pytest.mark.parametrize(
    ("filename", "text", "reason"),
    [
        ("broken.toml", 'description = "x"\n', "system_prompt"),
        ("empty.toml", 'description = "  "\nsystem_prompt = "p"\n', "description"),
        ("bad.toml", "not = toml = here", "TOML"),
        ("My Bot.toml", VALID, "名称"),
        ("UPPER.toml", VALID, "名称"),
        ("long.toml", f'description = "x"\nsystem_prompt = "{"字" * 8001}"\n', "8000"),
        ("desc.toml", f'description = "{"字" * 201}"\nsystem_prompt = "p"\n', "200"),
        ("label-long.toml", VALID + f'label = "{"字" * 17}"\n', "16"),
        ("label-empty.toml", VALID + 'label = " "\n', "label"),
        ("label-type.toml", VALID + "label = 3\n", "label"),
        ("label-newline.toml", VALID + 'label = "a\\nb"\n', "label"),
        ("label-escape.toml", VALID + 'label = "\\u001b[31m红"\n', "控制字符"),
    ],
)
def test_invalid_files_are_skipped_with_reason(tmp_path, warnings, filename, text, reason):
    write(tmp_path, filename, text)
    write(tmp_path, "coder.toml", VALID)
    personas = load_personas(tmp_path, warnings.append)
    assert set(personas) == {DEFAULT_PERSONA, "coder"}
    assert len(warnings) == 1
    assert filename in warnings[0] and reason in warnings[0]


def test_non_toml_files_are_ignored(tmp_path, warnings):
    write(tmp_path, "notes.txt", "hello")
    assert set(load_personas(tmp_path, warnings.append)) == {DEFAULT_PERSONA}
    assert warnings == []


@pytest.mark.parametrize("name", ["../../.env", "../secrets", "a/b", "", "x" * 33, "Coder", "co der"])
def test_path_like_or_malformed_names_are_invalid(name):
    assert not is_valid_name(name)


@pytest.mark.parametrize("name", ["coder", "a", "my-bot-2", "x" * 32])
def test_valid_names(name):
    assert is_valid_name(name)


def test_builtin_assistant_label():
    personas = load_personas(None, lambda m: None)
    assert personas[DEFAULT_PERSONA].display_name == "助手"


def test_label_is_optional_and_falls_back_to_name(tmp_path, warnings):
    write(tmp_path, "coder.toml", VALID)
    write(tmp_path, "teacher.toml", VALID + 'label = " 老师 "\n')
    personas = load_personas(tmp_path, warnings.append)
    assert personas["coder"].display_name == "coder"
    assert personas["teacher"].display_name == "老师"
    assert warnings == []
