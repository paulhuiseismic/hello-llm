"""Fake OpenAI client and stream events shared by the tests."""

import json
from types import SimpleNamespace

import httpx2  # ships with openai; used only to build fake responses
import openai
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage

URL = "https://example.invalid/openai/v1/responses"
REQ = httpx2.Request("POST", URL)

CREATED = SimpleNamespace(type="response.created")


def delta(text):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def tool_call(name, arguments, call_id="call_1"):
    """An output item asking to run a tool; `arguments` is a dict or a raw JSON string."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return ResponseFunctionToolCall(type="function_call", name=name, arguments=raw, call_id=call_id)


def message(text):
    content = [{"type": "output_text", "text": text, "annotations": []}]
    return ResponseOutputMessage(id="msg_1", type="message", role="assistant", status="completed", content=content)


def completed(
    input_tokens=10, output_tokens=5, cached_tokens=0, response_id="resp_1", with_details=True, output=()
):
    details = SimpleNamespace(cached_tokens=cached_tokens) if with_details else None
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens, input_tokens_details=details)
    return SimpleNamespace(
        type="response.completed", response=SimpleNamespace(id=response_id, usage=usage, output=list(output))
    )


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
        # The input list keeps growing between requests; record what was sent this time.
        sent = kwargs["input"]
        self.calls.append({**kwargs, "input": list(sent) if isinstance(sent, list) else sent})
        attempt = self.script.pop(0)
        if isinstance(attempt, BaseException):
            raise attempt
        return FakeStream(attempt)


class FakeSleep:
    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)
