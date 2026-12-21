"""Article summarizer: uv run summarizer <path>"""

import argparse

from hello_llm.cli import run_task


def build_user_message(text: str, args: argparse.Namespace) -> str:
    # The summarizer declares no task options, so args is unused.
    return f"<article>\n{text}\n</article>"


def main() -> None:
    run_task("summarizer", build_user_message)
