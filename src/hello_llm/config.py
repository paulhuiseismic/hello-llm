"""Load connection settings from the environment and the project's .env file."""

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

from hello_llm.llm import EXIT_NON_RETRYABLE, LLMError

REQUIRED_KEYS = ("API_KEY", "BASE_URL", "MODEL")


@dataclass(frozen=True)
class Config:
    api_key: str
    base_url: str
    model: str

    def __repr__(self) -> str:
        # Never expose the key in tracebacks or logs.
        return f"Config(api_key='***', base_url={self.base_url!r}, model={self.model!r})"


def load_config() -> Config:
    # Existing environment variables win over .env (load_dotenv does not override).
    load_dotenv(find_dotenv(usecwd=True))
    values = {key: os.getenv(key, "").strip() for key in REQUIRED_KEYS}
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise LLMError(
            f"缺少配置项：{', '.join(missing)}。请在 .env 或环境变量中设置。", EXIT_NON_RETRYABLE
        )
    return Config(api_key=values["API_KEY"], base_url=values["BASE_URL"], model=values["MODEL"])
