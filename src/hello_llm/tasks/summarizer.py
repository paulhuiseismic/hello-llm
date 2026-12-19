"""Article summarizer: uv run summarizer <path>"""

from hello_llm.cli import run_task


def build_user_message(text: str) -> str:
    return f"<article>\n{text}\n</article>"


def main() -> None:
    run_task("summarizer", build_user_message)
