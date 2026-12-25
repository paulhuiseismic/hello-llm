"""`uv run chat`: the terminal shell around chat.core. Argument parsing, the input loop, slash
commands and printing live here; replies go to stdout, notices and errors to stderr."""

import sqlite3
import sys
from collections.abc import Callable
from datetime import datetime

from hello_llm.chat import core, store
from hello_llm.chat.personas import DEFAULT_PERSONA, load_personas
from hello_llm.chat.settings import db_path, load_settings, personas_dir, project_root
from hello_llm.cli import EXIT_INPUT_ERROR, _ArgumentParser
from hello_llm.config import load_config
from hello_llm.llm import LLMError, Usage, make_client

USER_PROMPT = "你> "
EXIT_MESSAGE = "已退出，再见！"
RECENT_TURNS_ON_RESUME = 3
KIND_LABELS = {store.KIND_CHAT: "对话", store.KIND_SUMMARY: "摘要"}

HELP = """\
可用命令：
  /help              显示本帮助
  /title [标题]      显示当前会话标题；带参数时修改标题（最长 100 个字符）
  /switch [persona]  列出可用的 persona；带参数时切换 persona（保留对话上下文）
  /stats [all]       统计当前会话的 token 用量和成本；all 统计全部会话
  /exit              退出（也可以按 Ctrl+C 或 Ctrl+Z/Ctrl+D）

以 // 开头可以发送以 / 开头的普通消息，例如 //etc/hosts 是什么文件"""


def main(argv: list[str] | None = None, input_fn: Callable[[str], str] = input) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    # Piped input (`type questions.txt | uv run chat`) would otherwise be decoded with the
    # Windows code page; invalid bytes become U+FFFD instead of surrogates that cannot be sent.
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    args = _parse_args(argv)
    chat = _start(args)
    if chat is None:  # --list
        return
    try:
        _loop(chat, input_fn)
    finally:
        _discard_if_empty(chat)


# ---------- start-up ----------

def _parse_args(argv: list[str] | None):
    parser = _ArgumentParser(prog="chat", description="chat: 命令行多 persona 聊天机器人")
    parser.add_argument("--persona", help=f"新会话使用的 persona（默认 {DEFAULT_PERSONA}）")
    parser.add_argument("--resume", metavar="ID", help="恢复一个会话：完整标识或至少 8 位前缀")
    parser.add_argument("-c", "--continue", dest="continue_", action="store_true", help="继续最近的一个会话")
    parser.add_argument("--list", action="store_true", help="列出最近的会话后退出")
    args = parser.parse_args(argv)
    if args.list and (args.persona or args.resume or args.continue_):
        parser.error("--list 不能与 --persona、--resume 或 --continue 同时使用")
    if args.continue_ and args.resume:
        parser.error("--continue 不能与 --resume 同时使用")
    if (args.resume or args.continue_) and args.persona:
        parser.error("--resume 和 --continue 不能与 --persona 同时使用（恢复后可以用 /switch 切换 persona）")
    return args


def _start(args) -> core.Chat | None:
    """Everything before the first prompt. Fails with exit code 1 (bad input, settings, storage)
    or 2 (missing API config); none of these paths makes a network request."""
    try:
        root = project_root()
        settings = load_settings(root)
        personas = load_personas(personas_dir(root), _warn)
        if args.persona:
            core.resolve_persona(personas, args.persona)
        try:
            conn = store.connect(db_path(root))
            user_id = store.local_user_id(conn)
        except (sqlite3.Error, OSError) as e:  # OSError: e.g. the data directory cannot be created
            raise LLMError(f"无法打开会话存储 {db_path(root)}：{e}", EXIT_INPUT_ERROR) from None

        if args.list:
            _print_sessions(store.list_sessions(conn, user_id))
            return None

        session = None
        if args.resume:
            session = store.find_session(conn, user_id, args.resume)
        elif args.continue_:
            recent = store.list_sessions(conn, user_id)
            if not recent:
                raise store.SessionLookupError("暂无可以继续的会话，直接运行 uv run chat 开始新会话。")
            session = recent[0]
        if session is not None:
            if session.persona not in personas:
                _warn(f"会话的 persona「{session.persona}」已不可用，改用 {DEFAULT_PERSONA}。")
                store.update_persona(conn, session, DEFAULT_PERSONA)

        config = load_config()
        client = make_client(config)
        if session is None:
            session = store.create_session(conn, user_id, args.persona or DEFAULT_PERSONA)
    except LLMError as e:
        print(f"错误：{e.message}", file=sys.stderr)
        sys.exit(e.exit_code)
    except (core.ChatInputError, store.SessionLookupError) as e:
        print(f"错误：{e}", file=sys.stderr)
        sys.exit(EXIT_INPUT_ERROR)

    chat = core.Chat(
        conn=conn, client=client, model=config.model, settings=settings,
        personas=personas, session=session, warn=_warn,
    )
    if args.resume or args.continue_:
        _print_recent(chat)
    print(
        f"会话 {session.short_id} · persona：{session.persona} · 输入 /help 查看命令，/exit 退出",
        file=sys.stderr,
    )
    return chat


def _print_sessions(sessions: list[store.Session]) -> None:
    if not sessions:
        print("暂无会话。")
        return
    width = max(len(s.persona) for s in sessions)  # persona names are ASCII, so length = columns
    for s in sessions:
        print(f"{s.short_id}  {_local_time(s.updated_at)}  {s.persona:<{width}}  {s.title or '（未命名）'}")


def _print_recent(chat: core.Chat) -> None:
    s = chat.session
    turns = store.count_turns(chat.conn, s.id)
    first = max(turns - RECENT_TURNS_ON_RESUME + 1, 1)
    print(f"已恢复会话「{s.title or '（未命名）'}」，共 {turns} 轮，以下是最近 {turns - first + 1} 轮：", file=sys.stderr)
    for m in store.load_messages(chat.conn, s.id, first):
        print(f"{_speaker_prompt(chat, m)}{m.content}")
    print()


def _speaker_prompt(chat: core.Chat, m: store.Message) -> str:
    if m.role == "user":
        return USER_PROMPT
    persona = chat.personas.get(m.persona)  # the persona that wrote it may no longer exist
    return _reply_prompt(persona.display_name if persona else m.persona)


def _reply_prompt(display_name: str) -> str:
    return f"{display_name}> "


def _local_time(utc_text: str) -> str:
    return datetime.fromisoformat(utc_text).astimezone().strftime("%Y-%m-%d %H:%M")


def _discard_if_empty(chat: core.Chat) -> None:
    """A session without a single saved turn is not kept, so `--list` is not filled with empty ones."""
    try:
        store.delete_session_if_empty(chat.conn, chat.session)
    except sqlite3.Error as e:
        _warn(f"未能清理空会话（{e}）")


def _warn(message: str) -> None:
    print(f"警告：{message}", file=sys.stderr, flush=True)


# ---------- input loop ----------

def _loop(chat: core.Chat, input_fn: Callable[[str], str]) -> None:
    while True:
        try:
            line = input_fn(USER_PROMPT)
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C or end of input while idle: a normal exit. Windows may raise either one.
            print(f"\n{EXIT_MESSAGE}", file=sys.stderr)
            return
        text = line.strip()
        if not text:
            continue
        if text.startswith("//"):
            text = text[1:]  # escaped: a message that starts with "/"
        elif text.startswith("/"):
            if _command(chat, text):
                print(EXIT_MESSAGE, file=sys.stderr)
                return
            continue
        _turn(chat, text)


def _turn(chat: core.Chat, text: str) -> None:
    wrote = False
    usages: list[tuple[Usage, float | None]] = []
    reply_prompt = _reply_prompt(chat.personas[chat.session.persona].display_name)
    try:
        for piece in core.send_turn(chat, text, on_usage=lambda usage, cost: usages.append((usage, cost))):
            if not wrote:
                # Written with the first piece, so a reply that never starts leaves no stray prompt.
                sys.stdout.write(reply_prompt)
                wrote = True
            sys.stdout.write(piece)
            sys.stdout.flush()
        sys.stdout.write("\n")
        sys.stdout.flush()
    except core.ChatInputError as e:
        print(f"错误：{e}", file=sys.stderr)
        return
    except LLMError as e:
        _end_line(wrote)
        print(f"错误：{e.message}（这一轮未保存）", file=sys.stderr)
        return
    except KeyboardInterrupt:
        _end_line(wrote)
        print("已中断，这一轮未保存。", file=sys.stderr)
        return
    except sqlite3.Error as e:
        _end_line(wrote)
        print(f"错误：这一轮未能保存，之后的对话不会包含它（{e}）", file=sys.stderr)
        return
    if usages:
        print(_usage_line(*usages[-1]), file=sys.stderr, flush=True)

    try:
        if core.summary_due(chat):
            print("（正在整理上下文…）", file=sys.stderr, flush=True)
            core.summarize_if_due(chat)
    except KeyboardInterrupt:
        print("已取消整理上下文，将在下一轮重试。", file=sys.stderr)
    except sqlite3.Error as e:
        print(f"警告：摘要未能保存，将在下一轮重试（{e}）", file=sys.stderr)


def _usage_line(usage: Usage, cost: float | None) -> str:
    cost_text = f"成本 ${cost:.6f}" if cost is not None else "成本未知（未配置单价）"
    return (
        f"（token：输入 {usage.input_tokens:,}（缓存 {usage.cached_tokens:,}）"
        f" · 输出 {usage.output_tokens:,} · {cost_text}）"
    )


def _end_line(wrote: bool) -> None:
    if wrote:
        sys.stdout.write("\n")
        sys.stdout.flush()


# ---------- slash commands ----------

def _command(chat: core.Chat, text: str) -> bool:
    """Run a slash command locally; it is never sent to the model. Returns True to exit."""
    name, _, arg = text[1:].partition(" ")
    name, arg = name.lower(), arg.strip()
    try:
        if name == "exit":
            return True
        if name == "help":
            print(HELP)
        elif name == "title":
            _title(chat, arg)
        elif name == "switch":
            _switch(chat, arg)
        elif name == "stats":
            _stats(chat, arg)
        else:
            print(f"未知命令：/{name}，输入 /help 查看可用命令。", file=sys.stderr)
    except core.ChatInputError as e:
        print(f"错误：{e}", file=sys.stderr)
    except sqlite3.Error as e:
        print(f"错误：保存失败（{e}）", file=sys.stderr)
    return False


def _title(chat: core.Chat, arg: str) -> None:
    if not arg:
        print(f"当前标题：{chat.session.title or '（未命名）'}")
        return
    print(f"标题已改为：{core.set_title(chat, arg)}")


def _switch(chat: core.Chat, arg: str) -> None:
    if not arg:
        print("可用的 persona（* 为当前）：")
        width = max(len(name) for name in chat.personas)  # persona names are ASCII, so length = columns
        for name in sorted(chat.personas):
            p = chat.personas[name]
            mark = "*" if name == chat.session.persona else " "
            print(f" {mark} {name:<{width}} [{p.source}] {p.description}")
        return
    persona = core.switch_persona(chat, arg)
    print(f"已切换到 persona：{persona.name}（之前的对话上下文保留）")


def _stats(chat: core.Chat, arg: str) -> None:
    if arg not in ("", "all"):
        raise core.ChatInputError("用法：/stats 或 /stats all")
    everything = arg == "all"
    session_id = None if everything else chat.session.id
    rows = store.usage_stats(chat.conn, chat.session.user_id, session_id)
    scope = "全部会话" if everything else f"当前会话 {chat.session.short_id}"
    print(f"用量统计（{scope}）")
    if not rows:
        print("暂无用量记录。")
        return
    # Each CJK header character is two columns wide, so pad to (column width - CJK count).
    print(f"{'类型'}  {'次数':>4}{'输入':>10}{'缓存':>10}{'输出':>10}{'成本 (USD)':>12}")
    for r in rows:
        cost = None if r.unknown_cost_calls == r.calls else r.cost_usd
        _stats_line(KIND_LABELS.get(r.kind, r.kind), r.calls, r.input_tokens, r.cached_tokens, r.output_tokens, cost)
    calls = sum(r.calls for r in rows)
    unknown = sum(r.unknown_cost_calls for r in rows)
    _stats_line(
        "合计",
        calls,
        sum(r.input_tokens for r in rows),
        sum(r.cached_tokens for r in rows),
        sum(r.output_tokens for r in rows),
        None if unknown == calls else sum(r.cost_usd for r in rows),
    )
    if unknown:
        print(f"注意：有 {unknown} 次调用的模型未配置单价，成本未知，未计入成本合计。")


def _stats_line(label: str, calls: int, input_tokens: int, cached: int, output: int, cost: float | None) -> None:
    # CJK labels are two columns wide; pad by display width so the numbers line up.
    cost_text = f"{cost:>14.6f}" if cost is not None else f"{'未知':>12}"  # "未知" is 4 columns wide
    print(f"{label}{' ' * (6 - 2 * len(label))}{calls:>6}{input_tokens:>12,}{cached:>12,}{output:>12,}{cost_text}")
