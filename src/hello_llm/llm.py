"""Shared LLM call: streaming output, timeouts, retry with backoff, error mapping."""

import random
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import openai

MAX_RETRIES = 4
MAX_DELAY_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 10.0
READ_TIMEOUT_SECONDS = 60.0

# Exit codes (see README)
EXIT_NON_RETRYABLE = 2
EXIT_RETRIES_EXHAUSTED = 3
EXIT_INCOMPLETE = 4


class LLMError(Exception):
    """An error that should end the CLI with a message and a specific exit code."""

    def __init__(self, message: str, exit_code: int):
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code


class _StreamEventError(Exception):
    """An `error` / `response.failed` event received inside the stream."""


@dataclass(frozen=True)
class Usage:
    """Token usage of one completed response, as reported by the service."""

    input_tokens: int
    cached_tokens: int
    output_tokens: int
    response_id: str


def make_client(config) -> openai.OpenAI:
    # SDK retries are disabled: retries are handled by stream_text.
    return openai.OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        max_retries=0,
        timeout=openai.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
    )


def stream_text(
    system: str,
    user: str | list[dict],
    *,
    model: str,
    client,
    sleep: Callable[[float], None] = time.sleep,
    on_usage: Callable[[Usage], None] | None = None,
    tools: list[dict] | None = None,
    on_output: Callable[[list[dict]], None] | None = None,
) -> Iterator[str]:
    """Yield text deltas. Retries only before the first delta has been yielded.

    `user` is either one user message, or a list of input items sent as-is: messages
    ({"role": "user"|"assistant", "content": str}), earlier output items, tool results.
    `tools` are offered to the model but never run here. `on_usage` and `on_output` are
    each called once, after the response completed normally, and never for a failed or
    incomplete response; `on_output` gets every output item (tool calls included) as
    dicts that can be sent back in the next request.
    """
    # Only sent when given, so requests without tools stay exactly as they were.
    extra = {} if tools is None else {"tools": tools}
    for attempt in range(MAX_RETRIES + 1):
        started = False
        usage = None
        output = None
        try:
            with client.responses.create(
                model=model, instructions=system, input=user, stream=True, **extra
            ) as stream:
                for event in stream:
                    if event.type == "response.output_text.delta":
                        started = True
                        yield event.delta
                    elif event.type == "response.completed":
                        usage = _usage(event)
                        output = event.response.output if on_output is not None else None
                    elif event.type in ("error", "response.failed"):
                        raise _StreamEventError(_event_error_message(event))
                    elif event.type == "response.incomplete":
                        # Not retried: the same input would hit the same limit or filter.
                        # LLMError is not an API error, so the except below re-raises it.
                        raise LLMError(_incomplete_message(event), EXIT_INCOMPLETE)
            if on_usage is not None and usage is not None:
                on_usage(usage)
            if on_output is not None and output is not None:
                on_output([item.model_dump(exclude_none=True, by_alias=True) for item in output])
            return
        except Exception as e:
            reason, retryable = _classify(e)
            if reason is None:
                raise
            if started:
                raise LLMError(
                    f"输出不完整：生成过程中出错（{reason}），以上内容可能被截断。", EXIT_INCOMPLETE
                ) from e
            if not retryable:
                raise LLMError(_non_retryable_message(e, reason), EXIT_NON_RETRYABLE) from e
            if attempt == MAX_RETRIES:
                raise LLMError(
                    f"重试 {MAX_RETRIES} 次后仍然失败，最后一次错误：{reason}", EXIT_RETRIES_EXHAUSTED
                ) from e
            delay = compute_delay(e, attempt)
            print(f"{reason}，{delay:.1f}s 后重试 ({attempt + 1}/{MAX_RETRIES})", file=sys.stderr, flush=True)
            sleep(delay)


def _classify(e: Exception) -> tuple[str | None, bool]:
    """Return (short reason, retryable). Reason None means: not an API error, re-raise.

    The SDK wraps transport errors raised while iterating a stream into
    APITimeoutError / APIConnectionError, and SSE error events into APIError.
    """
    if isinstance(e, openai.APIStatusError):
        status = e.status_code
        return str(status), status == 429 or status >= 500
    if isinstance(e, openai.APITimeoutError):
        return "请求超时", True
    if isinstance(e, openai.APIConnectionError):
        return "连接错误", True
    if isinstance(e, _StreamEventError):
        return f"服务端错误: {e}", True
    if isinstance(e, openai.APIError):
        return f"服务端错误: {e.message}", True
    return None, False


def _non_retryable_message(e: Exception, reason: str) -> str:
    status = getattr(e, "status_code", None)
    if status in (401, 403):
        return f"鉴权失败（{status}）：请检查 .env 中的 API_KEY 是否正确、是否有权限。"
    if status == 404:
        return "资源不存在（404）：请检查 .env 中的 MODEL（部署名）和 BASE_URL。"
    detail = getattr(e, "message", None) or str(e)
    return f"请求被拒绝（{reason}）：{detail}"


def _event_error_message(event) -> str:
    if event.type == "error":
        return getattr(event, "message", None) or "未知错误"
    error = getattr(getattr(event, "response", None), "error", None)
    return getattr(error, "message", None) or "response.failed"


def _usage(event) -> Usage | None:
    response = getattr(event, "response", None)
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    details = getattr(usage, "input_tokens_details", None)
    return Usage(
        input_tokens=usage.input_tokens or 0,
        cached_tokens=getattr(details, "cached_tokens", None) or 0,
        output_tokens=usage.output_tokens or 0,
        response_id=getattr(response, "id", None) or "",
    )


def _incomplete_message(event) -> str:
    details = getattr(getattr(event, "response", None), "incomplete_details", None)
    reason = getattr(details, "reason", None)
    if reason == "max_output_tokens":
        return "输出不完整：已达到模型单次输出长度上限，以上内容被截断。"
    if reason == "content_filter":
        return "输出不完整：内容被服务端内容过滤中断。"
    return f"输出不完整（原因：{reason or '未知'}）。"


def compute_delay(e: Exception, attempt: int) -> float:
    """Retry-After (capped) if the server sent one, else exponential backoff with jitter."""
    retry_after = _retry_after_seconds(e)
    if retry_after is not None:
        return min(retry_after, MAX_DELAY_SECONDS)
    return min(2**attempt + random.uniform(0, 1), MAX_DELAY_SECONDS)


def _retry_after_seconds(e: Exception) -> float | None:
    response = getattr(e, "response", None)
    if response is None:
        return None
    headers = response.headers
    try:
        if "retry-after-ms" in headers:
            return max(float(headers["retry-after-ms"]) / 1000, 0.0)
        if "retry-after" in headers:
            return max(float(headers["retry-after"]), 0.0)
    except ValueError:
        # HTTP-date form or garbage: fall back to exponential backoff.
        return None
    return None
