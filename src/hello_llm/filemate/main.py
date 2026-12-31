"""`uv run filemate`: the terminal shell around filemate.core. The input loop, the approval prompt,
slash commands and printing live here; replies go to stdout, everything else about a turn to stderr."""

import json
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from hello_llm.chat.main import EXIT_MESSAGE, USER_PROMPT, _usage_line, _warn
from hello_llm.chat.settings import load_settings, project_root
from hello_llm.cli import EXIT_INPUT_ERROR, _ArgumentParser
from hello_llm.config import load_config
from hello_llm.filemate import core, store, tools, workspace
from hello_llm.llm import LLMError, Usage, make_client

REPLY_PROMPT = "助手> "
CONFIRM_PROMPT = "是否同意？[y/N] "
DEFAULT_LOG_ENTRIES = 20
MAX_LOG_ENTRIES = 200
MAX_SHOWN_CHARS = 80

STATUS_LABELS = {store.OK: "成功", store.ERROR: "失败", store.DENIED: "被拒绝", store.CANCELLED: "被取消"}
APPROVAL_LABELS = {None: "不需要", store.APPROVED: "同意", store.DENIED: "拒绝"}

HELP = f"""\
可用命令：
  /help         显示本帮助
  /log [N]      显示最近 N 条工具调用记录（1 到 {MAX_LOG_ENTRIES}，默认 {DEFAULT_LOG_ENTRIES}），包含之前的会话
  /stats [all]  统计当前会话的工具调用、token 用量和成本；all 统计全部会话
  /exit         退出（也可以按 Ctrl+C 或 Ctrl+Z/Ctrl+D）

以 // 开头可以发送以 / 开头的普通消息。删除和覆盖文件之前会先询问你，同意后无法撤销。"""


def main(argv: list[str] | None = None, input_fn: Callable[[str], str] = input) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    # As in chat: piped input is UTF-8 whatever the Windows code page is.
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    _ArgumentParser(prog="filemate", description="filemate: 命令行文件管理助手，只操作 workspace/ 中的文件").parse_args(argv)
    Terminal(_start(), input_fn).loop()


# ---------- start-up ----------

def _start() -> core.Assistant:
    """Fails with exit code 1 (settings, workspace, storage) or 2 (missing API config), always
    before any network request."""
    try:
        root = project_root()
        settings = load_settings(root)
        folder = _open_workspace(root / "workspace")
        db_path = root / "data" / "filemate.db"
        try:
            conn = store.connect(db_path)
        except (sqlite3.Error, OSError) as e:
            raise LLMError(f"无法打开记录存储 {db_path}：{e}", EXIT_INPUT_ERROR) from None
        config = load_config()
        client = make_client(config)
    except LLMError as e:
        print(f"错误：{e.message}", file=sys.stderr)
        sys.exit(e.exit_code)
    print(f"workspace：{folder} · 输入 /help 查看命令，/exit 退出", file=sys.stderr)
    return core.Assistant(
        conn=conn, client=client, model=config.model, settings=settings, root=folder,
        session_id=uuid4().hex, approve=lambda request: False,  # replaced by Terminal
    )


def _open_workspace(folder: Path) -> Path:
    if workspace.is_link(folder):  # it could lead out of the project
        raise LLMError(f"workspace 不可用：{folder} 是链接，请换成普通文件夹", EXIT_INPUT_ERROR)
    try:
        folder.mkdir(exist_ok=True)
    except FileExistsError:
        raise LLMError(f"workspace 不可用：{folder} 是文件，不是文件夹", EXIT_INPUT_ERROR) from None
    except OSError as e:
        raise LLMError(f"workspace 不可用：无法创建 {folder}：{e.strerror}", EXIT_INPUT_ERROR) from None
    return folder.resolve()


# ---------- session ----------

class Terminal:
    """The assistant's terminal: it knows whether the cursor is in the middle of a reply."""

    def __init__(self, assistant: core.Assistant, input_fn: Callable[[str], str]) -> None:
        self.assistant = assistant
        self.input_fn = input_fn
        self.mid_reply = False
        self.calls: list[store.ToolCall] = []  # of the current turn
        self.usages: list[tuple[Usage, float | None]] = []
        assistant.approve = self.approve
        assistant.on_tool = self.on_tool
        assistant.on_usage = lambda usage, cost: self.usages.append((usage, cost))
        assistant.warn = lambda message: self.notice(f"警告：{message}")

    def loop(self) -> None:
        while True:
            try:
                line = self.input_fn(USER_PROMPT)
            except (KeyboardInterrupt, EOFError):
                print(f"\n{EXIT_MESSAGE}", file=sys.stderr)
                return
            text = line.strip()
            if not text:
                continue
            if text.startswith("//"):
                text = text[1:]  # escaped: a message that starts with "/"
            elif text.startswith("/"):
                if _command(self.assistant, text):
                    print(EXIT_MESSAGE, file=sys.stderr)
                    return
                continue
            limit = self.assistant.settings.max_message_chars
            if len(text) > limit:
                print(f"错误：消息过长（{len(text)} 个字符），最多 {limit} 个字符", file=sys.stderr)
                continue
            self.turn(text)

    def turn(self, text: str) -> None:
        self.calls, self.usages = [], []
        try:
            # closing(): on Ctrl+C the turn is wound up now, not whenever the generator is collected.
            with closing(core.run_turn(self.assistant, text)) as pieces:
                for piece in pieces:
                    if not self.mid_reply:
                        sys.stdout.write(REPLY_PROMPT)
                        self.mid_reply = True
                    sys.stdout.write(piece)
                    sys.stdout.flush()
            self.end_reply()
        except LLMError as e:
            self.stopped(f"错误：{e.message}")
        except core.ToolLimitReached as e:
            self.stopped(f"错误：{e}，已停止")
        except KeyboardInterrupt:
            self.stopped("已中断。")
        if self.usages:
            usages = [usage for usage, _ in self.usages]
            costs = [cost for _, cost in self.usages]
            total = Usage(
                sum(u.input_tokens for u in usages), sum(u.cached_tokens for u in usages),
                sum(u.output_tokens for u in usages), "",
            )
            # One turn uses one model, so either every cost is known or none is.
            self.notice(_usage_line(total, None if None in costs else sum(costs)))

    def stopped(self, message: str) -> None:
        if self.calls:
            self.notice(f"{message}\n（这一轮已停止；已经执行的文件操作不会撤销，助手会记得这些操作）")
        else:
            self.notice(f"{message}\n（这条消息没有计入上下文，可以重新发送）")

    def notice(self, message: str) -> None:
        self.end_reply()
        print(message, file=sys.stderr, flush=True)

    def end_reply(self) -> None:
        if self.mid_reply:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.mid_reply = False

    def on_tool(self, call: store.ToolCall) -> None:
        self.calls.append(call)
        status = STATUS_LABELS[call.status] + (f"：{escape(call.error)}" if call.error else "")
        self.notice(f"[tool] {escape(call.tool)} {_arguments(call)}  {status} ({_duration(call.duration_ms)})")

    def approve(self, request: tools.Approval) -> bool:
        """Only a person typing y or yes at a terminal can agree."""
        self.notice(_describe(request))
        if not sys.stdin.isatty():
            # Reading here would take the next piped message for an answer.
            self.notice("已拒绝：需要在交互式终端中确认。")
            return False
        try:
            answer = self.input_fn(CONFIRM_PROMPT)
        except EOFError:
            print(file=sys.stderr)
            return False
        except KeyboardInterrupt:
            print(file=sys.stderr)  # leave the prompt's line
            raise
        return answer.strip().lower() in ("y", "yes")


# ---------- formatting ----------

def escape(text: str) -> str:
    """Show control and invisible characters as escapes, so a file name cannot forge output."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


def _describe(request: tools.Approval) -> str:
    path = escape(request.path)
    if request.action == tools.OVERWRITE:
        what = f"覆盖文件：{path}（{_size(request.size)} → {_size(request.new_size)}）"
    elif request.kind == workspace.FOLDER:
        what = f"删除文件夹：{path}（{request.files} 个文件，共 {_size(request.size)}）"
    else:
        what = f"删除文件：{path}（{_size(request.size)}）"
    return f"[需要确认] {what}\n此操作无法撤销。输入 y 或 yes 同意，其他输入都视为拒绝。"


def _size(size: float) -> str:
    if size < 1024:
        return f"{size:.0f} B"
    for unit in ("KB", "MB"):
        size /= 1024
        if size < 1024:
            return f"{size:.1f}".removesuffix(".0") + f" {unit}"
    return f"{size / 1024:.1f} GB"


def _duration(ms: float) -> str:
    return "<1 ms" if 0 < ms < 1 else f"{ms:.0f} ms"


def _arguments(call: store.ToolCall) -> str:
    shown = []
    for key, value in json.loads(call.arguments).items():
        if isinstance(value, dict) and "chars" in value:  # write_file content
            text = f"{value['chars']} 个字符"
        else:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if len(text) > MAX_SHOWN_CHARS:
            text = text[:MAX_SHOWN_CHARS] + "…"
        shown.append(escape(f"{key}={text}"))
    return " ".join(shown)


# ---------- slash commands ----------

def _command(assistant: core.Assistant, text: str) -> bool:
    """Run a slash command locally; it is never sent to the model. Returns True to exit."""
    name, _, arg = text[1:].partition(" ")
    name, arg = name.lower(), arg.strip()
    try:
        if name == "exit":
            return True
        if name == "help":
            print(HELP)
        elif name == "log":
            _log(assistant, arg)
        elif name == "stats":
            _stats(assistant, arg)
        else:
            print(f"未知命令：/{escape(name)}，输入 /help 查看可用命令。", file=sys.stderr)
    except sqlite3.Error as e:
        print(f"错误：无法读取记录（{e}）", file=sys.stderr)
    return False


def _log(assistant: core.Assistant, arg: str) -> None:
    try:
        limit = int(arg) if arg else DEFAULT_LOG_ENTRIES
    except ValueError:
        limit = 0
    if not 1 <= limit <= MAX_LOG_ENTRIES:
        print(f"用法：/log 或 /log N，N 为 1 到 {MAX_LOG_ENTRIES}", file=sys.stderr)
        return
    calls = store.recent_tool_calls(assistant.conn, store.LOCAL_USER, limit)
    if not calls:
        print("暂无工具调用记录。")
        return
    for call in calls:
        when = datetime.fromisoformat(call.created_at).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        # Labels are CJK, two columns per character: pad to 6 and 6 columns.
        status, approval = (
            label + " " * (6 - 2 * len(label)) for label in (STATUS_LABELS[call.status], APPROVAL_LABELS[call.approval])
        )
        error = f"  {escape(call.error)}" if call.error else ""
        print(
            f"{when}  {escape(call.tool):<14}  {status}  授权：{approval}  {_duration(call.duration_ms):>8}"
            f"  {_arguments(call)}{error}"
        )


def _stats(assistant: core.Assistant, arg: str) -> None:
    if arg not in ("", "all"):
        print("用法：/stats 或 /stats all", file=sys.stderr)
        return
    session_id = None if arg == "all" else assistant.session_id
    print(f"统计（{'全部会话' if arg == 'all' else '当前会话'}）")
    rows = store.tool_stats(assistant.conn, store.LOCAL_USER, session_id)
    if rows:
        names = [escape(row.tool) for row in rows]
        width = max(len(name) for name in names)  # tool names are ASCII, so length = columns
        print(f"{'工具':<{width - 2}}{'次数':>6}{'成功':>6}{'失败':>6}{'被拒绝':>5}{'被取消':>5}{'平均':>8}{'最长':>8}")
        for name, row in zip(names, rows):
            print(f"{name:<{width}}{_counts(row.calls, row.ok, row.error, row.denied, row.cancelled)}"
                  f"{_optional_duration(row.avg_ms):>10}{_optional_duration(row.max_ms):>10}")
        totals = (sum(getattr(row, key) for row in rows) for key in ("calls", "ok", "error", "denied", "cancelled"))
        print(f"{'合计':<{width - 2}}{_counts(*totals)}")
    else:
        print("暂无工具调用记录。")

    usage = store.usage_stats(assistant.conn, store.LOCAL_USER, session_id)
    if not usage.requests:
        print("暂无 token 用量记录。")
        return
    known = usage.unknown_cost_requests < usage.requests
    print(
        f"模型请求 {usage.requests} 次 · 输入 {usage.input_tokens:,}（缓存 {usage.cached_tokens:,}）"
        f" · 输出 {usage.output_tokens:,} · 成本 {f'${usage.cost_usd:.6f}' if known else '未知'}"
    )
    if usage.unknown_cost_requests:
        print(f"注意：有 {usage.unknown_cost_requests} 次请求的模型未配置单价，成本未知，未计入成本合计。")


def _counts(*values: int) -> str:
    return "".join(f"{value:>8}" for value in values)


def _optional_duration(ms: float | None) -> str:
    return "-" if ms is None else _duration(ms)
