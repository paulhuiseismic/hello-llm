"""The agent loop: ask the model, run the tools it requests, return the results, repeat.

No terminal I/O here: reply text is yielded, and everything else goes through callbacks.
"""

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from hello_llm.chat.settings import ChatSettings, compute_cost
from hello_llm.cli import load_prompt
from hello_llm.filemate import store, tools
from hello_llm.filemate.store import ToolCall
from hello_llm.filemate.workspace import WorkspaceError
from hello_llm.llm import Usage, stream_text

MAX_TOOL_CALLS_PER_TURN = 30

NOT_EXECUTED = "已取消，没有执行"
INTERRUPTED = "执行中被用户中断，可能只完成了一部分"


class ToolLimitReached(Exception):
    """The model asked for more tool calls than one turn allows."""


@dataclass
class Assistant:
    """One run of filemate; a plain bundle of what a turn needs."""

    conn: sqlite3.Connection
    client: object
    model: str
    settings: ChatSettings
    root: Path  # resolved workspace directory
    session_id: str
    approve: Callable[[tools.Approval], bool]
    on_tool: Callable[[ToolCall], None] = lambda call: None
    on_usage: Callable[[Usage, float | None], None] = lambda usage, cost: None
    warn: Callable[[str], None] = lambda message: None
    sleep: Callable[[float], None] = field(default=time.sleep)
    history: list[dict] = field(default_factory=list)
    turn_no: int = 0


def run_turn(assistant: Assistant, text: str) -> Iterator[str]:
    """Stream the reply to `text`, running tools in between.

    If the turn stops early (model error, Ctrl+C, too many calls) the exception propagates.
    A turn in which no tool was handled is then forgotten. Otherwise its finished part stays
    in the history, because the files may have changed and the model has to know.
    """
    history = assistant.history
    start = len(history)
    handled = 0
    assistant.turn_no += 1
    history.append({"role": "user", "content": text})
    try:
        while True:
            output: list[dict] = []
            yield from stream_text(
                load_prompt("filemate"),
                history,
                model=assistant.model,
                client=assistant.client,
                sleep=assistant.sleep,
                on_usage=lambda usage: _record_usage(assistant, usage),
                tools=tools.TOOLS,
                on_output=output.extend,
            )
            # Everything goes back unchanged, including reasoning items if there are any.
            history.extend(output)
            calls = [item for item in output if item["type"] == "function_call"]
            if not calls:
                return
            for call in calls:
                if handled == MAX_TOOL_CALLS_PER_TURN:
                    raise ToolLimitReached(f"这一轮已达到 {MAX_TOOL_CALLS_PER_TURN} 次工具调用的上限")
                handled += 1
                _run_call(assistant, call)
    except BaseException:  # GeneratorExit and KeyboardInterrupt too
        if handled == 0:
            del history[start:]
        else:
            _cancel_open_calls(assistant, start)
        raise


def _run_call(assistant: Assistant, call: dict) -> None:
    """Handle one tool call: check, ask, execute, then log it and add its result."""
    name = call["name"]
    status, approval, error, duration_ms = store.OK, None, None, 0.0
    data: dict = {}
    started = None
    interrupted = False
    try:
        args = tools.parse_arguments(name, call["arguments"])
        request = tools.needed_approval(assistant.root, name, args)
        if request is not None:
            approval = store.DENIED  # until the user says yes; also right if they press Ctrl+C
            if assistant.approve(request):
                approval = store.APPROVED
        if approval == store.DENIED:
            status, error = store.DENIED, "用户拒绝了这个操作，没有执行"
        else:
            started = time.perf_counter()
            data = tools.execute(assistant.root, name, args, approved=approval == store.APPROVED)
    except (WorkspaceError, OSError) as e:
        status, error = store.ERROR, tools.error_text(e)
    except KeyboardInterrupt:
        status, error = store.CANCELLED, NOT_EXECUTED if started is None else INTERRUPTED
        interrupted = True
    if started is not None:
        duration_ms = (time.perf_counter() - started) * 1000

    result = {"ok": True, **data} if error is None else {"ok": False, "error": error}
    _finish_call(assistant, call, result, status, approval, duration_ms, error)
    if interrupted:
        raise KeyboardInterrupt


def _finish_call(assistant, call, result, status, approval=None, duration_ms=0.0, error=None) -> None:
    # The result first: the next request is invalid if any call has none.
    text = json.dumps(result, ensure_ascii=False).encode("utf-8", errors="replace").decode("utf-8")
    assistant.history.append({"type": "function_call_output", "call_id": call["call_id"], "output": text})
    record = ToolCall(
        turn_no=assistant.turn_no, tool=call["name"], arguments=store.shorten_arguments(call["name"], call["arguments"]),
        status=status, approval=approval, duration_ms=duration_ms, error=error,
    )
    try:
        store.save_tool_call(assistant.conn, store.LOCAL_USER, assistant.session_id, record)
    except sqlite3.Error as e:
        assistant.warn(f"工具调用未能写入记录（{e}）")
    assistant.on_tool(record)


def _cancel_open_calls(assistant: Assistant, start: int) -> None:
    turn = assistant.history[start:]
    answered = {item["call_id"] for item in turn if item.get("type") == "function_call_output"}
    for item in turn:
        if item.get("type") == "function_call" and item["call_id"] not in answered:
            _finish_call(
                assistant, item, {"ok": False, "error": NOT_EXECUTED}, store.CANCELLED, error=NOT_EXECUTED
            )


def _record_usage(assistant: Assistant, usage: Usage) -> None:
    cost = compute_cost(assistant.settings, assistant.model, usage)
    try:
        store.save_usage(
            assistant.conn, store.LOCAL_USER, assistant.session_id, assistant.turn_no, assistant.model, usage, cost
        )
    except sqlite3.Error as e:  # raising here would break off the model request
        assistant.warn(f"token 用量未能写入记录（{e}）")
    assistant.on_usage(usage, cost)
