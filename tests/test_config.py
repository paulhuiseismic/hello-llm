import pytest

from hello_llm.config import REQUIRED_KEYS, load_config
from hello_llm.llm import LLMError

FAKE_KEY = "sk-test-not-a-real-key-1234"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    # Run from an empty dir so the project's real .env is never loaded.
    monkeypatch.chdir(tmp_path)
    for key in REQUIRED_KEYS:
        monkeypatch.delenv(key, raising=False)


def set_all(monkeypatch):
    monkeypatch.setenv("API_KEY", FAKE_KEY)
    monkeypatch.setenv("BASE_URL", "https://example.invalid/openai/v1/")
    monkeypatch.setenv("MODEL", "test-model")


def test_complete_config(monkeypatch):
    set_all(monkeypatch)
    config = load_config()
    assert config.api_key == FAKE_KEY
    assert config.base_url == "https://example.invalid/openai/v1/"
    assert config.model == "test-model"


def test_missing_api_key_names_the_key(monkeypatch):
    set_all(monkeypatch)
    monkeypatch.delenv("API_KEY")
    with pytest.raises(LLMError) as exc:
        load_config()
    assert exc.value.exit_code == 2
    assert "API_KEY" in exc.value.message


def test_blank_value_counts_as_missing(monkeypatch):
    set_all(monkeypatch)
    monkeypatch.setenv("MODEL", "   ")
    with pytest.raises(LLMError) as exc:
        load_config()
    assert "MODEL" in exc.value.message


def test_reads_dotenv_in_cwd(tmp_path):
    (tmp_path / ".env").write_text(
        f"API_KEY={FAKE_KEY}\nBASE_URL=https://example.invalid/\nMODEL=m\n", encoding="utf-8"
    )
    assert load_config().model == "m"


def test_error_and_repr_do_not_leak_key(monkeypatch):
    set_all(monkeypatch)
    monkeypatch.delenv("MODEL")
    with pytest.raises(LLMError) as exc:
        load_config()
    assert FAKE_KEY not in exc.value.message

    monkeypatch.setenv("MODEL", "m")
    assert FAKE_KEY not in repr(load_config())
