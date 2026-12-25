"""Persona presets: built-in TOML files in the package, overridden by the project's personas/."""

import re
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from hello_llm.llm import LLMError

DEFAULT_PERSONA = "assistant"
NAME_PATTERN = re.compile(r"[a-z0-9-]{1,32}")
MAX_DESCRIPTION_CHARS = 200
MAX_SYSTEM_PROMPT_CHARS = 8000
MAX_LABEL_CHARS = 16

SOURCE_BUILTIN = "内置"
SOURCE_CUSTOM = "自定义"


@dataclass(frozen=True)
class Persona:
    name: str
    description: str
    system_prompt: str
    source: str
    label: str = ""  # optional display name for the reply prompt; never sent to the model

    @property
    def display_name(self) -> str:
        return self.label or self.name


def is_valid_name(name: str) -> bool:
    return NAME_PATTERN.fullmatch(name) is not None


def load_personas(user_dir: Path | None, warn: Callable[[str], None]) -> dict[str, Persona]:
    """Load built-in personas, then the user's. A valid user file replaces the built-in
    persona of the same name; invalid files are skipped with a warning."""
    builtin_dir = resources.files("hello_llm") / "personas"
    personas = _load_dir(_toml_files(builtin_dir.iterdir()), SOURCE_BUILTIN, warn)
    if user_dir is not None and user_dir.is_dir():
        personas.update(_load_dir(_toml_files(user_dir.iterdir()), SOURCE_CUSTOM, warn))
    if DEFAULT_PERSONA not in personas:
        raise LLMError(f"没有可用的默认 persona「{DEFAULT_PERSONA}」", 1)
    return personas


def _toml_files(entries: Iterable) -> list:
    return sorted((e for e in entries if e.name.endswith(".toml") and e.is_file()), key=lambda e: e.name)


def _load_dir(files: list, source: str, warn: Callable[[str], None]) -> dict[str, Persona]:
    loaded = {}
    for file in files:
        try:
            persona = _parse(file, source)
        except ValueError as e:
            warn(f"跳过 persona 文件 {file.name}：{e}")
            continue
        loaded[persona.name] = persona
    return loaded


def _parse(file, source: str) -> Persona:
    name = file.name[: -len(".toml")]
    if not is_valid_name(name):
        raise ValueError("名称只能包含小写字母、数字和连字符，长度 1 到 32")
    try:
        data = tomllib.loads(file.read_text(encoding="utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"不是有效的 TOML：{e}") from None
    description = _text_field(data, "description", MAX_DESCRIPTION_CHARS)
    system_prompt = _text_field(data, "system_prompt", MAX_SYSTEM_PROMPT_CHARS)
    label = _label_field(data)
    return Persona(name=name, description=description, system_prompt=system_prompt, source=source, label=label)


def _text_field(data: dict, key: str, max_chars: int) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"缺少或为空的字段 {key}")
    value = value.strip()
    if len(value) > max_chars:
        raise ValueError(f"字段 {key} 超过 {max_chars} 个字符")
    return value


def _label_field(data: dict) -> str:
    if "label" not in data:
        return ""
    value = _text_field(data, "label", MAX_LABEL_CHARS)
    # Printed in the terminal: no line breaks or control characters (such as ANSI escapes).
    if not value.isprintable():
        raise ValueError("字段 label 不能包含换行或控制字符")
    return value
