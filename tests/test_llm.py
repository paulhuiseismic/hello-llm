from types import SimpleNamespace

import openai
import pytest

from fakes import CREATED, REQ, FakeClient, FakeSleep, completed, delta, message, rate_limited, status_error, tool_call
from hello_llm.config import Config
from hello_llm.llm import LLMError, Usage, compute_delay, make_client, stream_text


# ---------- helpers ----------

def run(client, sleep=None):
    sleep = sleep or FakeSleep()
    return "".join(stream_text("sys", "user", model="m", client=client, sleep=sleep)), sleep


# ---------- client config ----------

def test_make_client_disables_sdk_retries_and_sets_timeouts():
    client = make_client(Config(api_key="k", base_url="https://example.invalid/", model="m"))
    assert client.max_retries == 0
    assert client.timeout.connect == 10.0
    assert client.timeout.read == 60.0


# ---------- happy path ----------

def test_streams_deltas_in_order_and_passes_request_args():
    client = FakeClient([CREATED, delta("Hel"), delta("lo"), SimpleNamespace(type="response.completed")])
    pieces = list(stream_text("sys", "user", model="m", client=client, sleep=FakeSleep()))
    assert pieces == ["Hel", "lo"]
    assert client.calls == [{"model": "m", "instructions": "sys", "input": "user", "stream": True}]


# ---------- retryable ----------

def test_retries_after_429_then_succeeds():
    client = FakeClient(rate_limited(), [delta("ok")])
    text, sleep = run(client)
    assert text == "ok"
    assert len(client.calls) == 2
    assert len(sleep.calls) == 1


def test_honours_retry_after_header():
    client = FakeClient(rate_limited({"retry-after": "5"}), [delta("ok")])
    _, sleep = run(client)
    assert sleep.calls == [5.0]


def test_honours_retry_after_ms_header():
    client = FakeClient(rate_limited({"retry-after-ms": "1500"}), [delta("ok")])
    _, sleep = run(client)
    assert sleep.calls == [1.5]


def test_delay_is_capped_at_30_seconds():
    assert compute_delay(rate_limited({"retry-after": "120"}), 0) == 30.0
    assert compute_delay(openai.APITimeoutError(request=REQ), 10) == 30.0


def test_backoff_without_header_is_exponential_with_jitter():
    e = openai.APIConnectionError(request=REQ)
    for attempt in range(4):
        delay = compute_delay(e, attempt)
        assert 2**attempt <= delay <= 2**attempt + 1


def test_unparseable_retry_after_falls_back_to_backoff():
    delay = compute_delay(rate_limited({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}), 0)
    assert 1 <= delay <= 2


def test_gives_up_after_4_retries_with_exit_code_3():
    client = FakeClient(*[rate_limited() for _ in range(5)])
    with pytest.raises(LLMError) as exc:
        run(client)
    assert exc.value.exit_code == 3
    assert len(client.calls) == 5


@pytest.mark.parametrize(
    "error",
    [
        openai.APITimeoutError(request=REQ),
        openai.APIConnectionError(request=REQ),
        status_error(openai.InternalServerError, 503),
    ],
    ids=["timeout", "connection", "503"],
)
def test_timeouts_connection_and_5xx_are_retried(error):
    client = FakeClient(error, [delta("ok")])
    text, _ = run(client)
    assert text == "ok"
    assert len(client.calls) == 2


def test_disconnect_after_created_but_before_first_delta_is_retried():
    client = FakeClient([CREATED, openai.APIConnectionError(request=REQ)], [delta("ok")])
    text, _ = run(client)
    assert text == "ok"
    assert len(client.calls) == 2


def test_error_event_before_first_delta_is_retried():
    client = FakeClient([CREATED, SimpleNamespace(type="error", message="overloaded")], [delta("ok")])
    text, _ = run(client)
    assert text == "ok"


# ---------- non-retryable ----------

@pytest.mark.parametrize(
    ("cls", "status", "hint"),
    [
        (openai.AuthenticationError, 401, "API_KEY"),
        (openai.PermissionDeniedError, 403, "API_KEY"),
        (openai.NotFoundError, 404, "MODEL"),
        (openai.BadRequestError, 400, "context length exceeded"),
    ],
)
def test_client_errors_fail_fast_with_exit_code_2(cls, status, hint):
    client = FakeClient(status_error(cls, status, message="context length exceeded"))
    sleep = FakeSleep()
    with pytest.raises(LLMError) as exc:
        run(client, sleep)
    assert exc.value.exit_code == 2
    assert hint in exc.value.message
    assert len(client.calls) == 1
    assert sleep.calls == []


# ---------- after first delta ----------

def test_failure_after_first_delta_is_not_retried_exit_code_4():
    client = FakeClient([delta("partial"), openai.APITimeoutError(request=REQ)], [delta("never")])
    received = []
    with pytest.raises(LLMError) as exc:
        for piece in stream_text("sys", "user", model="m", client=client, sleep=FakeSleep()):
            received.append(piece)
    assert exc.value.exit_code == 4
    assert received == ["partial"]
    assert len(client.calls) == 1


# ---------- visibility ----------

def test_retry_status_goes_to_stderr_not_stdout(capsys):
    client = FakeClient(rate_limited({"retry-after": "3"}), rate_limited(), [delta("ok")])
    run(client)
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert "429" in lines[0] and "3.0s" in lines[0] and "(1/4)" in lines[0]
    assert "(2/4)" in lines[1]


# ---------- response.incomplete ----------

def incomplete(reason):
    details = SimpleNamespace(reason=reason) if reason else None
    return SimpleNamespace(type="response.incomplete", response=SimpleNamespace(incomplete_details=details))


def test_incomplete_after_output_keeps_text_exit_code_4():
    client = FakeClient([delta("part"), incomplete("max_output_tokens")], [delta("never")])
    received = []
    with pytest.raises(LLMError) as exc:
        for piece in stream_text("sys", "user", model="m", client=client, sleep=FakeSleep()):
            received.append(piece)
    assert exc.value.exit_code == 4
    assert "长度上限" in exc.value.message
    assert received == ["part"]
    assert len(client.calls) == 1


def test_incomplete_content_filter_exit_code_4():
    client = FakeClient([delta("x"), incomplete("content_filter")])
    with pytest.raises(LLMError) as exc:
        run(client)
    assert exc.value.exit_code == 4
    assert "内容过滤" in exc.value.message


def test_incomplete_before_any_output_is_not_retried():
    sleep = FakeSleep()
    client = FakeClient([CREATED, incomplete(None)], [delta("never")])
    with pytest.raises(LLMError) as exc:
        run(client, sleep)
    assert exc.value.exit_code == 4
    assert "输出不完整" in exc.value.message
    assert len(client.calls) == 1
    assert sleep.calls == []


# ---------- multi-turn input ----------

MESSAGES = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "again"},
]


def test_message_list_is_sent_as_input_unchanged():
    client = FakeClient([delta("ok")])
    text = "".join(stream_text("sys", MESSAGES, model="m", client=client, sleep=FakeSleep()))
    assert text == "ok"
    assert client.calls[0]["input"] == MESSAGES
    assert client.calls[0]["instructions"] == "sys"


def test_message_list_is_retried_like_single_input():
    client = FakeClient(rate_limited(), [delta("ok")])
    sleep = FakeSleep()
    text = "".join(stream_text("sys", MESSAGES, model="m", client=client, sleep=sleep))
    assert text == "ok"
    assert len(client.calls) == 2
    assert client.calls[1]["input"] == MESSAGES
    assert len(sleep.calls) == 1


# ---------- usage ----------

def collect(client, **kwargs):
    seen = []
    text = "".join(stream_text("sys", "user", model="m", client=client, sleep=FakeSleep(), on_usage=seen.append, **kwargs))
    return text, seen


def test_usage_reported_after_normal_completion():
    client = FakeClient([delta("ok"), completed(1000, 500, 200, "resp_42")])
    text, seen = collect(client)
    assert text == "ok"
    assert seen == [Usage(input_tokens=1000, cached_tokens=200, output_tokens=500, response_id="resp_42")]


def test_missing_cached_tokens_reported_as_zero():
    client = FakeClient([delta("ok"), completed(10, 5, with_details=False)])
    _, seen = collect(client)
    assert seen[0].cached_tokens == 0


def test_usage_only_reported_for_the_successful_attempt():
    client = FakeClient(rate_limited(), [delta("ok"), completed(7, 3, response_id="resp_ok")])
    _, seen = collect(client)
    assert [u.response_id for u in seen] == ["resp_ok"]


def test_no_usage_for_incomplete_or_failed_responses():
    seen = []
    client = FakeClient([delta("part"), incomplete("max_output_tokens")])
    with pytest.raises(LLMError):
        for _ in stream_text("sys", "user", model="m", client=client, sleep=FakeSleep(), on_usage=seen.append):
            pass
    client = FakeClient(status_error(openai.AuthenticationError, 401))
    with pytest.raises(LLMError):
        for _ in stream_text("sys", "user", model="m", client=client, sleep=FakeSleep(), on_usage=seen.append):
            pass
    assert seen == []


def test_without_callback_completed_usage_is_ignored():
    client = FakeClient([delta("ok"), completed()])
    text, _ = run(client)
    assert text == "ok"


# ---------- tool calls ----------

TOOLS = [{"type": "function", "name": "list_files", "parameters": {}}]


def run_with_tools(client):
    """Returns (text pieces, list of on_output calls, error or None)."""
    outputs, pieces = [], []
    try:
        for piece in stream_text(
            "s", "u", model="m", client=client, sleep=FakeSleep(), tools=TOOLS, on_output=outputs.append
        ):
            pieces.append(piece)
    except LLMError as e:
        return pieces, outputs, e
    return pieces, outputs, None


def test_tool_calls_are_handed_over_in_order_after_completion():
    calls = [tool_call("list_files", {"path": "."}, "c1"), tool_call("read_file", {"path": "a.txt"}, "c2")]
    client = FakeClient([delta("先看看"), completed(output=[message("先看看"), *calls])])
    pieces, outputs, error = run_with_tools(client)
    assert error is None and pieces == ["先看看"]
    assert client.calls[0]["tools"] == TOOLS
    [items] = outputs
    assert [i["type"] for i in items] == ["message", "function_call", "function_call"]
    assert [(i["name"], i["arguments"], i["call_id"]) for i in items[1:]] == [
        ("list_files", '{"path": "."}', "c1"), ("read_file", '{"path": "a.txt"}', "c2"),
    ]


def test_request_without_tools_has_no_tools_argument():
    client = FakeClient([completed()])
    list(stream_text("s", "u", model="m", client=client))
    assert "tools" not in client.calls[0]


def test_broken_tool_call_stream_is_retried_and_only_the_good_response_counts():
    arguments_delta = SimpleNamespace(type="response.function_call_arguments.delta", delta='{"pa')
    client = FakeClient(
        [CREATED, arguments_delta, openai.APIConnectionError(request=REQ)],
        [completed(output=[tool_call("list_files", {"path": "b"}, "c2")])],
    )
    _, outputs, error = run_with_tools(client)
    assert error is None
    assert [[i["call_id"] for i in items] for items in outputs] == [["c2"]]


@pytest.mark.parametrize(
    "ending",
    [
        openai.APIConnectionError(request=REQ),
        SimpleNamespace(
            type="response.incomplete",
            response=SimpleNamespace(
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                output=[tool_call("delete_file", {"path": "a"})],
            ),
        ),
    ],
    ids=["disconnect-after-text", "incomplete"],
)
def test_unfinished_response_hands_over_no_tool_calls(ending):
    _, outputs, error = run_with_tools(FakeClient([delta("好"), ending]))
    assert error.exit_code == 4
    assert outputs == []
