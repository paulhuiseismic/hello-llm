# hello-llm

Single-purpose LLM "task" CLIs on Azure OpenAI. Each task is one command that reads a text file and
streams the model's answer to stdout:

```bash
uv run summarizer article.md          # summarize an article
uv run translator article.md          # translate Chinese <-> English
uv run translator article.md --to ja  # translate into a chosen language
```

All tasks share one LLM client with streaming output, timeouts, retry with backoff and clear error
messages, so a new task only needs a system prompt and a few lines of code.

## Setup

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root (it is git-ignored — never commit it):

```dotenv
API_KEY=<your Azure OpenAI key>
BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
MODEL=<deployment name>
```

| Variable | Meaning |
|---|---|
| `API_KEY` | Azure OpenAI API key |
| `BASE_URL` | The v1 endpoint of your Azure OpenAI / Foundry resource |
| `MODEL` | Deployment (model) name |

Environment variables that are already set take precedence over `.env`.

## Usage

Every task takes one UTF-8 text file (`.md`, `.txt`, ...) and streams its result to stdout. Retry
notices and errors go to stderr, so redirecting stdout (`> out.md`) saves only the result.

### Summarizer

```bash
uv run summarizer article.md
uv run summarizer article.md > summary.md
```

The summary follows the article's language and has three sections: one-sentence summary, 3–7 key
points, 3–5 keywords. Very short articles get only the one-sentence summary.

### Translator

```bash
# No --to: Chinese -> English, anything else -> Chinese
uv run translator article.md

# Choose the target language
uv run translator article.md --to ja > article.ja.md
```

`--to` accepts `zh`, `en`, `ja`, `ko`, `fr`, `de`, `es`; any other value exits with code 1 before calling
the API. The translation keeps the Markdown structure, leaves code blocks, inline code and URLs
untouched, and contains only the translated text. Very long documents can hit the model's output
limit; the translator then stops with exit code 4 instead of silently returning a cut-off text.

### Retries and timeouts

- Before the first token arrives, `429`, `5xx`, connection errors and timeouts are retried up to 4
  times with exponential backoff plus jitter. `Retry-After` is honoured. No single wait is longer
  than 30 s. Each retry prints a line such as `429，3.2s 后重试 (2/4)` to stderr.
- `401` / `403` / `404` / `400` are not retried.
- Once output has started, errors are not retried (that would repeat text). The partial output is
  kept and the exit code is 4.
- If the service reports the response as incomplete (output limit reached, content filter), it is
  not retried either: the partial output is kept, the reason goes to stderr, and the exit code is 4.
- Timeouts: 10 s to connect, 60 s maximum gap between streamed chunks.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Bad arguments (missing path, unknown option, unsupported `--to` value) or input file (missing, directory, empty, not UTF-8) |
| 2 | Non-retryable error: missing config, 401/403 (check `API_KEY`), 404 (check `MODEL` / `BASE_URL`), 400 |
| 3 | Still failing after 4 retries |
| 4 | Output incomplete: the stream broke after output had started, or the response was cut off (output limit or content filter) |
| 130 | Interrupted with Ctrl+C |

## Tests

```bash
uv run pytest
```

Tests mock the API and never make network calls.

## Project layout

```
src/hello_llm/
  config.py              load API_KEY / BASE_URL / MODEL
  llm.py                 streaming call, retry/backoff, error mapping (shared)
  cli.py                 run_task(): args, task options, input file, output, exit codes (shared)
  prompts/summarizer.md  summarizer system prompt
  prompts/translator.md  translator system prompt
  tasks/summarizer.py    the summarizer command
  tasks/translator.py    the translator command (--to option)
tests/
```

## Adding a new task

Example: a `rewriter` command with a `--style` option.

1. Write the system prompt in `src/hello_llm/prompts/rewriter.md`, using the same
   Role / Task / Constraints / Output / Input sections as the existing prompts.
2. Create `src/hello_llm/tasks/rewriter.py`:

   ```python
   import argparse

   from hello_llm.cli import run_task


   def add_arguments(parser: argparse.ArgumentParser) -> None:
       # Optional: only needed if the task has its own options.
       parser.add_argument("--style", choices=["formal", "casual"], default="formal")


   def build_user_message(text: str, args: argparse.Namespace) -> str:
       return f"<style>{args.style}</style>\n<text>\n{text}\n</text>"


   def main() -> None:
       run_task("rewriter", build_user_message, add_arguments=add_arguments)
   ```

   A task without options omits `add_arguments` and ignores `args` (see `tasks/summarizer.py`).
   Option values outside `choices` are rejected with exit code 1 before any API call.

3. Register the command in `pyproject.toml`, then run `uv sync`:

   ```toml
   [project.scripts]
   rewriter = "hello_llm.tasks.rewriter:main"
   ```

4. Add `tests/test_rewriter.py` for the prompt, the options and the message format.
