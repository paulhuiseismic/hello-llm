import pytest

from hello_llm.chat.settings import ChatSettings, Price, compute_cost, load_settings
from hello_llm.llm import LLMError, Usage


def write(tmp_path, text):
    (tmp_path / "chat.toml").write_text(text, encoding="utf-8")


def test_defaults_without_file(tmp_path):
    s = load_settings(tmp_path)
    assert (s.window_turns, s.summary_batch, s.summary_max_chars, s.max_message_chars) == (3, 3, 3000, 32000)
    assert s.pricing == {}


def test_partial_config_keeps_other_defaults(tmp_path):
    write(tmp_path, "[limits]\nmax_message_chars = 8000\n")
    s = load_settings(tmp_path)
    assert s.max_message_chars == 8000
    assert (s.window_turns, s.summary_batch) == (3, 3)


def test_full_config(tmp_path):
    write(
        tmp_path,
        '[context]\nwindow_turns = 4\nsummary_batch = 2\nsummary_max_chars = 1500\n'
        '[pricing."gpt-x"]\ninput = 2.0\ncached_input = 0.5\noutput = 8\n',
    )
    s = load_settings(tmp_path)
    assert (s.window_turns, s.summary_batch, s.summary_max_chars) == (4, 2, 1500)
    assert s.pricing == {"gpt-x": Price(input=2.0, cached_input=0.5, output=8.0)}


@pytest.mark.parametrize(
    "text",
    [
        "[context]\nwindow_turns = 0\n",
        "[context]\nsummary_batch = 1.5\n",
        "[context]\nsummary_max_chars = 0\n",
        "[limits]\nmax_message_chars = -1\n",
        "[limits]\nmax_message_chars = true\n",
        "context = 3\n",
        '[pricing."m"]\ninput = 1\n',
        '[pricing."m"]\ninput = -1\noutput = 1\n',
        "not toml at all [",
    ],
    ids=["window-0", "batch-float", "summary-chars-0", "limit-negative", "limit-bool", "section-not-table",
         "price-missing-output", "price-negative", "bad-toml"],
)
def test_invalid_config_exits_1(tmp_path, text):
    write(tmp_path, text)
    with pytest.raises(LLMError) as exc:
        load_settings(tmp_path)
    assert exc.value.exit_code == 1


def test_cost_formula():
    s = ChatSettings(pricing={"m": Price(input=2.0, cached_input=0.5, output=8.0)})
    usage = Usage(input_tokens=1000, cached_tokens=200, output_tokens=500, response_id="r")
    assert compute_cost(s, "m", usage) == pytest.approx((800 * 2.0 + 200 * 0.5 + 500 * 8.0) / 1_000_000)


def test_cached_price_defaults_to_input_price(tmp_path):
    write(tmp_path, '[pricing."m"]\ninput = 2.0\noutput = 8.0\n')
    assert load_settings(tmp_path).pricing["m"].cached_input == 2.0


def test_cost_unknown_without_price():
    usage = Usage(input_tokens=10, cached_tokens=0, output_tokens=5, response_id="r")
    assert compute_cost(ChatSettings(), "m", usage) is None
