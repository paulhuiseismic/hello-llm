"""Shared command-line flow for every task: args, input file, prompt, streaming output, exit codes."""

import argparse
import sys
from collections.abc import Callable
from importlib import resources
from pathlib import Path

from hello_llm.config import load_config
from hello_llm.llm import LLMError, make_client, stream_text

EXIT_INPUT_ERROR = 1
EXIT_INTERRUPTED = 130


class _ArgumentParser(argparse.ArgumentParser):
    # argparse exits with 2 on usage errors; 2 is reserved for API errors here.
    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(EXIT_INPUT_ERROR, f"{self.prog}: 参数错误：{message}\n")


def load_prompt(name: str) -> str:
    return (resources.files("hello_llm") / "prompts" / f"{name}.md").read_text(encoding="utf-8")


def run_task(
    prompt_name: str,
    build_user_message: Callable[[str, argparse.Namespace], str],
    argv: list[str] | None = None,
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = _ArgumentParser(prog=prompt_name, description=f"{prompt_name}: 读取一个文本文件并流式输出结果")
    parser.add_argument("path", help="输入文件路径（UTF-8 文本）")
    if add_arguments is not None:
        add_arguments(parser)  # task-specific options, e.g. --to
    # Option values (choices=...) are validated here, before any file read or API call.
    args = parser.parse_args(argv)

    wrote_output = False
    try:
        text = _read_input(Path(args.path))
        system = load_prompt(prompt_name)
        user = build_user_message(text, args)
        config = load_config()
        client = make_client(config)
        for piece in stream_text(system, user, model=config.model, client=client):
            sys.stdout.write(piece)
            sys.stdout.flush()
            wrote_output = True
        sys.stdout.write("\n")
        sys.stdout.flush()
    except LLMError as e:
        if wrote_output:
            sys.stdout.write("\n")
            sys.stdout.flush()
        print(f"错误：{e.message}", file=sys.stderr)
        sys.exit(e.exit_code)
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        sys.exit(EXIT_INTERRUPTED)


def _read_input(path: Path) -> str:
    if not path.exists():
        raise LLMError(f"文件不存在：{path}", EXIT_INPUT_ERROR)
    if not path.is_file():
        raise LLMError(f"不是文件：{path}", EXIT_INPUT_ERROR)
    try:
        # utf-8-sig: still UTF-8, but tolerates the BOM some Windows editors add.
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise LLMError(f"文件不是 UTF-8 编码：{path}", EXIT_INPUT_ERROR) from None
    except OSError as e:
        raise LLMError(f"无法读取文件：{path}（{e.strerror}）", EXIT_INPUT_ERROR) from None
    if not text.strip():
        raise LLMError(f"文件为空：{path}", EXIT_INPUT_ERROR)
    return text
