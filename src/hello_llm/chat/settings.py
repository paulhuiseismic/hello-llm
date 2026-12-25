"""Chat settings from chat.toml (context window, summary batch and size, message limit, prices) and paths."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from hello_llm.llm import LLMError, Usage

EXIT_CONFIG_ERROR = 1

DEFAULT_WINDOW_TURNS = 3
DEFAULT_SUMMARY_BATCH = 3
DEFAULT_SUMMARY_MAX_CHARS = 3000
DEFAULT_MAX_MESSAGE_CHARS = 32000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    cached_input: float
    output: float


@dataclass(frozen=True)
class ChatSettings:
    window_turns: int = DEFAULT_WINDOW_TURNS
    summary_batch: int = DEFAULT_SUMMARY_BATCH
    summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS
    max_message_chars: int = DEFAULT_MAX_MESSAGE_CHARS
    pricing: dict[str, Price] = field(default_factory=dict)


# All project-relative paths live here. They resolve against the current working
# directory, matching how `uv run chat` is started from the project root.
def project_root() -> Path:
    return Path.cwd()


def settings_path(root: Path) -> Path:
    return root / "chat.toml"


def personas_dir(root: Path) -> Path:
    return root / "personas"


def db_path(root: Path) -> Path:
    return root / "data" / "chat.db"


def load_settings(root: Path) -> ChatSettings:
    path = settings_path(root)
    if not path.exists():
        return ChatSettings()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise LLMError(f"配置文件 {path.name} 格式错误：{e}", EXIT_CONFIG_ERROR) from None
    except OSError as e:
        raise LLMError(f"无法读取配置文件 {path.name}：{e.strerror}", EXIT_CONFIG_ERROR) from None

    context = _table(data, "context")
    limits = _table(data, "limits")
    return ChatSettings(
        window_turns=_positive_int(context, "window_turns", DEFAULT_WINDOW_TURNS, "context"),
        summary_batch=_positive_int(context, "summary_batch", DEFAULT_SUMMARY_BATCH, "context"),
        summary_max_chars=_positive_int(context, "summary_max_chars", DEFAULT_SUMMARY_MAX_CHARS, "context"),
        max_message_chars=_positive_int(limits, "max_message_chars", DEFAULT_MAX_MESSAGE_CHARS, "limits"),
        pricing=_pricing(_table(data, "pricing")),
    )


def compute_cost(settings: ChatSettings, model: str, usage: Usage) -> float | None:
    """Cost in US dollars at the current prices, or None when the model has no price."""
    price = settings.pricing.get(model)
    if price is None:
        return None
    uncached = max(usage.input_tokens - usage.cached_tokens, 0)
    return (
        uncached * price.input + usage.cached_tokens * price.cached_input + usage.output_tokens * price.output
    ) / 1_000_000


def _table(data: dict, key: str) -> dict:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise LLMError(f"配置无效：[{key}] 必须是一个表", EXIT_CONFIG_ERROR)
    return value


def _positive_int(table: dict, key: str, default: int, section: str) -> int:
    if key not in table:
        return default
    value = table[key]
    # bool is a subclass of int in Python; `true` is not a valid count.
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise LLMError(f"配置无效：{section}.{key} 必须是正整数，当前为 {value!r}", EXIT_CONFIG_ERROR)
    return value


def _price_value(model: str, entry: dict, key: str) -> float:
    value = entry[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise LLMError(f"配置无效：pricing.\"{model}\".{key} 必须是非负数，当前为 {value!r}", EXIT_CONFIG_ERROR)
    return float(value)


def _pricing(table: dict) -> dict[str, Price]:
    prices = {}
    for model, entry in table.items():
        if not isinstance(entry, dict):
            raise LLMError(f"配置无效：pricing.\"{model}\" 必须是一个表", EXIT_CONFIG_ERROR)
        for key in ("input", "output"):
            if key not in entry:
                raise LLMError(f"配置无效：pricing.\"{model}\" 缺少 {key}", EXIT_CONFIG_ERROR)
        input_price = _price_value(model, entry, "input")
        cached = _price_value(model, entry, "cached_input") if "cached_input" in entry else input_price
        prices[model] = Price(input=input_price, cached_input=cached, output=_price_value(model, entry, "output"))
    return prices
