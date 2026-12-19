# hello-llm

Single-purpose LLM "task" CLIs on Azure OpenAI. Each task is one command that reads a text file and
streams the model's answer to stdout. The first task is an article summarizer:

```bash
uv run summarizer article.md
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

```bash
# Stream a summary to the terminal
uv run summarizer article.md

# Save only the summary; retry notices and errors still show on the terminal (stderr)
uv run summarizer article.md > summary.md
```

The input is any UTF-8 text file (`.md`, `.txt`, ...). The summary follows the article's language and
has three sections: one-sentence summary, 3–7 key points, 3–5 keywords. Very short articles get only
the one-sentence summary.

### Retries and timeouts

- Before the first token arrives, `429`, `5xx`, connection errors and timeouts are retried up to 4
  times with exponential backoff plus jitter. `Retry-After` is honoured. No single wait is longer
  than 30 s. Each retry prints a line such as `429，3.2s 后重试 (2/4)` to stderr.
- `401` / `403` / `404` / `400` are not retried.
- Once output has started, errors are not retried (that would repeat text). The partial output is
  kept and the exit code is 4.
- Timeouts: 10 s to connect, 60 s maximum gap between streamed chunks.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Bad arguments or input file (missing, directory, empty, not UTF-8) |
| 2 | Non-retryable error: missing config, 401/403 (check `API_KEY`), 404 (check `MODEL` / `BASE_URL`), 400 |
| 3 | Still failing after 4 retries |
| 4 | Output incomplete: the stream broke after output had started |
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
  cli.py                 run_task(): args, input file, output, exit codes (shared)
  prompts/summarizer.md  system prompt
  tasks/summarizer.py    the summarizer command
tests/
```

## Adding a new task

Example: a `translator` command.

1. Write the system prompt in `src/hello_llm/prompts/translator.md`, using the same
   Role / Task / Constraints / Output / Input sections as `summarizer.md`.
2. Create `src/hello_llm/tasks/translator.py`:

   ```python
   from hello_llm.cli import run_task


   def build_user_message(text: str) -> str:
       return f"<text>\n{text}\n</text>"


   def main() -> None:
       run_task("translator", build_user_message)
   ```

3. Register the command in `pyproject.toml`, then run `uv sync`:

   ```toml
   [project.scripts]
   translator = "hello_llm.tasks.translator:main"
   ```

4. Add `tests/test_translator.py` for the prompt and the message format.

