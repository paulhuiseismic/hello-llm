"""Translator: uv run translator <path> [--to LANG]"""

import argparse

from hello_llm.cli import run_task

# Language code -> name given to the model (a name is less ambiguous than a bare code).
LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--to",
        choices=list(LANGUAGES),
        default=None,
        help="目标语言；不传时中英互译（原文主要是中文则译为英文，否则译为中文）",
    )


def build_user_message(text: str, args: argparse.Namespace) -> str:
    message = f"<text>\n{text}\n</text>"
    if args.to is not None:
        message = f"<target_language>{LANGUAGES[args.to]} ({args.to})</target_language>\n" + message
    return message


def main() -> None:
    run_task("translator", build_user_message, add_arguments=add_arguments)
