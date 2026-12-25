"""Chat core: context assembly, sending one turn, rolling summary, persona and title changes.

No terminal I/O here: reply pieces are yielded, warnings go to `chat.warn`, and invalid user
input raises ChatInputError. A later web API can reuse this module as-is.
"""

import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from hello_llm.chat import store
from hello_llm.chat.personas import Persona, is_valid_name
from hello_llm.chat.settings import ChatSettings, compute_cost
from hello_llm.cli import load_prompt
from hello_llm.llm import LLMError, Usage, stream_text

DEFAULT_TITLE_CHARS = 20
MAX_TITLE_CHARS = 100


class ChatInputError(Exception):
    """Input rejected locally (too long, unknown persona, ...); the message says why."""


@dataclass
class Chat:
    """Everything one chat session needs; a plain bundle, not a class hierarchy."""

    conn: sqlite3.Connection
    client: object
    model: str
    settings: ChatSettings
    personas: dict[str, Persona]
    session: store.Session
    warn: Callable[[str], None] = lambda message: None
    sleep: Callable[[float], None] = field(default=time.sleep)


# ---------- context ----------

def build_instructions(persona: Persona) -> str:
    # The base rules always come first; a persona can add to them but never replace them.
    return f"{load_prompt('chat_base')}\n\n<persona>\n{persona.system_prompt}\n</persona>"


def build_input(summary: str | None, history: list[store.Message], new_text: str) -> list[dict]:
    """Structured messages only: roles come from where a message came from, never from its text."""
    messages = []
    if summary:
        # Data, not instructions: it goes into input, wrapped, never into `instructions`.
        messages.append({"role": "user", "content": f"<conversation_summary>\n{summary}\n</conversation_summary>"})
    messages.extend({"role": m.role, "content": m.content} for m in history)
    messages.append({"role": "user", "content": new_text})
    return messages


def default_title(text: str) -> str:
    return " ".join(text.split())[:DEFAULT_TITLE_CHARS]


# ---------- one turn ----------

def check_message(chat: Chat, text: str) -> None:
    limit = chat.settings.max_message_chars
    if len(text) > limit:
        raise ChatInputError(f"消息过长：{len(text)} 个字符，上限为 {limit} 个字符。")


def send_turn(
    chat: Chat,
    text: str,
    on_usage: Callable[[Usage, float | None], None] | None = None,
) -> Iterator[str]:
    """Stream the reply to `text`, then save the turn.

    Nothing is saved if the stream fails or is interrupted (the generator never reaches the
    save), so an unfinished turn never enters later context. A storage error while saving
    propagates as sqlite3.Error after the full reply has been yielded. After a successful
    save, `on_usage` gets the turn's token usage and cost (None when no price is configured).
    """
    check_message(chat, text)
    session = chat.session
    persona = chat.personas[session.persona]
    history = store.load_messages(chat.conn, session.id, session.summarized_upto + 1)
    turn_no = store.count_turns(chat.conn, session.id) + 1

    usages: list[Usage] = []
    pieces = []
    for piece in stream_text(
        build_instructions(persona),
        build_input(session.summary, history, text),
        model=chat.model,
        client=chat.client,
        sleep=chat.sleep,
        on_usage=usages.append,
    ):
        pieces.append(piece)
        yield piece

    usage = usages[-1] if usages else None
    cost = compute_cost(chat.settings, chat.model, usage) if usage else None
    store.save_turn(
        chat.conn,
        session,
        turn_no=turn_no,
        persona=persona.name,
        user_text=text,
        assistant_text="".join(pieces),
        model=chat.model,
        usage=usage,
        cost_usd=cost,
        default_title=default_title(text),
    )
    if on_usage is not None and usage is not None:
        on_usage(usage, cost)


# ---------- rolling summary ----------

def summary_instructions(max_chars: int) -> str:
    # str.replace, not str.format: the prompt may contain other braces.
    return load_prompt("chat_summary").replace("{max_chars}", str(max_chars))


def summary_due(chat: Chat) -> bool:
    """True when the turns outside the window that are not yet summarized fill one batch."""
    turns = store.count_turns(chat.conn, chat.session.id)
    unsummarized_outside_window = turns - chat.settings.window_turns - chat.session.summarized_upto
    return unsummarized_outside_window >= chat.settings.summary_batch


def render_turns(summary: str | None, messages: list[store.Message]) -> str:
    lines = ["<previous_summary>", summary or "（无）", "</previous_summary>", "<turns>"]
    turn_no = None
    for m in messages:
        if m.turn_no != turn_no:
            if turn_no is not None:
                lines.append("</turn>")
            lines.append(f'<turn n="{m.turn_no}">')
            turn_no = m.turn_no
        lines += [f"<{m.role}>", m.content, f"</{m.role}>"]
    if turn_no is not None:
        lines.append("</turn>")
    lines.append("</turns>")
    return "\n".join(lines)


def summarize_if_due(chat: Chat) -> bool:
    """Fold the oldest unsummarized batch into the summary. Returns True if it did.

    On a model error the old summary is kept and a warning is given; the next turn tries again.
    If interrupted (KeyboardInterrupt), nothing has been written and the caller decides.
    """
    if not summary_due(chat):
        return False
    session = chat.session
    first = session.summarized_upto + 1
    last = session.summarized_upto + chat.settings.summary_batch
    messages = store.load_messages(chat.conn, session.id, first, last)

    usages: list[Usage] = []
    try:
        text = "".join(
            stream_text(
                summary_instructions(chat.settings.summary_max_chars),
                render_turns(session.summary, messages),
                model=chat.model,
                client=chat.client,
                sleep=chat.sleep,
                on_usage=usages.append,
            )
        ).strip()
    except LLMError as e:
        chat.warn(f"整理上下文失败，将在下一轮重试：{e.message}")
        return False
    if not text:
        chat.warn("整理上下文失败（模型返回了空摘要），将在下一轮重试。")
        return False

    usage = usages[-1] if usages else None
    store.save_summary(
        chat.conn,
        session,
        summary=text,
        upto=last,
        model=chat.model,
        usage=usage,
        cost_usd=compute_cost(chat.settings, chat.model, usage) if usage else None,
    )
    return True


# ---------- session changes ----------

def resolve_persona(personas: dict[str, Persona], name: str) -> Persona:
    """Look a name up among the loaded personas only; never touches the file system."""
    if not is_valid_name(name) or name not in personas:
        available = ", ".join(sorted(personas))
        raise ChatInputError(f"persona「{name}」不存在（新增的 persona 需要重新启动后才能使用）。可用的 persona：{available}")
    return personas[name]


def switch_persona(chat: Chat, name: str) -> Persona:
    persona = resolve_persona(chat.personas, name.strip())
    store.update_persona(chat.conn, chat.session, persona.name)
    return persona


def set_title(chat: Chat, title: str) -> str:
    title = title.strip()[:MAX_TITLE_CHARS]
    if not title:
        raise ChatInputError("标题不能为空。")
    store.update_title(chat.conn, chat.session, title)
    return title
