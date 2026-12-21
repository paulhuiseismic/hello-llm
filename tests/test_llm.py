from types import SimpleNamespace

import httpx2  # ships with openai; used only to build fake responses
import openai
import pytest

from hello_llm.config import Config
from hello_llm.llm import LLMError, compute_delay, make_client, stream_text

URL = "https://example.invalid/openai/v1/responses"
REQ = httpx2.Request("POST", URL)


# ---------- helpers ----------

def delta(text):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


CREATED = SimpleNamespace(type="response.created")


def status_error(cls, status, headers=None, message="boom"):
    response = httpx2.Response(status, headers=headers or {}, request=REQ)
    return cls(message, response=response, body=None)


def rate_limited(headers=None):
    return status_error(openai.RateLimitError, 429, headers)


class FakeStream:
    def __init__(self, items):
        self.items = items

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item


class FakeClient:
    """Each script entry is one attempt: an exception raised by create(), or a list of
    events (exceptions inside the list are raised while iterating)."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        attempt = self.script.pop(0)
        if isinstance(attempt, BaseException):
            raise attempt
        return FakeStream(attempt)


class FakeSleep:
    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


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
