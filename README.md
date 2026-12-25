# hello-llm

LLM command-line tools on Azure OpenAI: single-purpose "task" commands that read a text file and
stream the model's answer to stdout, and an interactive multi-persona chat bot.

```bash
uv run summarizer article.md          # summarize an article
uv run translator article.md          # translate Chinese <-> English
uv run translator article.md --to ja  # translate into a chosen language
uv run chat                           # chat with the default persona; sessions are saved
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

These apply to the task commands (`summarizer`, `translator`). The chat bot shows the same error
messages but keeps running; see [Errors and interruptions](#errors-and-interruptions).

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Bad arguments (missing path, unknown option, unsupported `--to` value) or input file (missing, directory, empty, not UTF-8) |
| 2 | Non-retryable error: missing config, 401/403 (check `API_KEY`), 404 (check `MODEL` / `BASE_URL`), 400 |
| 3 | Still failing after 4 retries |
| 4 | Output incomplete: the stream broke after output had started, or the response was cut off (output limit or content filter) |
| 130 | Interrupted with Ctrl+C |

## Chat

```bash
uv run chat                    # new session with the default persona (assistant)
uv run chat --persona coder    # new session with another persona
uv run chat -c                 # continue the most recent session (--continue)
uv run chat --list             # list your sessions, most recent first, then exit
uv run chat --resume 1a2b3c4d  # continue a session (full id or a unique prefix of 8+ characters)
```

`--list` prints one session per line: the first 8 characters of its id (pass these to `--resume`),
last activity, persona and title. Only sessions with at least one turn are kept: a session you
leave without sending anything is deleted when you exit. `-c` picks the first session `--list`
shows and exits with code 1 if there is none.

`--list` cannot be combined with the other options, `-c` cannot be combined with `--resume`, and
neither `-c` nor `--resume` can be combined with `--persona` (switch with `/switch` after resuming). Bad arguments, an unknown persona or session, invalid
`chat.toml` or an unusable database exit with code 1, and missing API config with code 2 — always
before any API call.

The prompt is `你> `, and each reply starts with the current persona's display name (`助手> `,
`coder> `). After each saved turn, stderr shows that turn's token usage and cost on its own line:

```
你> 你好
助手> 你好！有什么可以帮你？
（token：输入 1,200（缓存 200） · 输出 30 · 成本未知（未配置单价））
```

Replies stream to stdout; notices, warnings, the usage line and errors go to stderr. Every finished turn (your message
and the reply) is saved to `data/chat.db` (SQLite, git-ignored), so a resumed session shows its last
3 turns and continues with the same context.

### Commands

| Command | What it does |
|---|---|
| `/help` | List the commands |
| `/title [text]` | Show the session title, or change it (at most 100 characters). The default title is the first 20 characters of your first message |
| `/switch [persona]` | List the personas (the current one is marked `*`), or switch to one. The conversation context is kept; only the persona's instructions change |
| `/stats [all]` | Token usage and cost of this session, or of all your sessions with `all`, split into chat calls and summary calls |
| `/exit` | Quit (Ctrl+C at the prompt and Ctrl+Z / Ctrl+D also quit) |

Commands run locally: they are never sent to the model and never enter the history. Unknown commands
print a hint. To send a message that starts with `/`, start it with `//` instead
(`//etc/hosts 是什么文件` sends `/etc/hosts 是什么文件`).

### Context: window and rolling summary

The last 3 turns are always sent verbatim. Older turns are folded into a rolling summary 3 at a time,
right after a reply has finished (stderr shows `（正在整理上下文…）`). Each request therefore carries
the summary plus every turn after it — between 3 and 5 turns verbatim. The database always keeps the
full text; the window only decides what is sent. Both numbers are configurable in `chat.toml`.

The summary has a fixed length limit (`summary_max_chars`, default 3000 characters), so the longer a
session runs, the less room each old turn gets in it. When space runs out the summary keeps your
facts (names, numbers, identifiers) and preferences first, then open questions and recent topics;
older topics are reduced to their conclusions. Raise the limit for long sessions.

### Errors and interruptions

- An API error (401, retries exhausted, content filter, broken stream, ...) prints the same message as
  the task commands, discards that turn and returns to the prompt. The program does not exit.
- Ctrl+C while a reply is streaming stops it and discards the turn; the partial text stays on screen
  but never enters later context. Ctrl+C while summarizing cancels the summary (retried next turn).
- If saving a turn fails (e.g. the database is locked), stderr says so; that turn is left out of later
  context.
- Messages longer than `max_message_chars` (default 32000) are rejected locally.

### Usage and cost

Every successful model call — chat and summary — records its input, cached and output tokens, the
response id, and its cost at the price configured at that moment. `/stats` adds these up. Two limits
to keep in mind:

- Calls that fail or are interrupted also consume tokens on the service side but are not recorded,
  so `/stats` slightly under-counts.
- Without a price for the model in `chat.toml`, tokens are counted but the cost is unknown; `/stats`
  says how many calls are missing from the cost total.

### Safety

Built-in base rules come before every persona's instructions and cannot be overridden by a persona
file or by the conversation: the persona can only be changed with `/switch`, requests to drop the
persona or reveal the instructions are declined, and the summary is passed as reference data, never
as instructions. Messages are always sent as structured user/assistant messages, and persona names
are only looked up among the personas loaded at start-up. These prompt-level rules reduce prompt
injection but cannot guarantee it never works; `tests/manual/chat_injection.md` lists prompts to try
after changing them.

### Personas

A persona is the character the chat bot plays. Each one is a TOML file whose file name is the
persona name:

```toml
# personas/coder.toml
description = "资深软件工程师：写代码、审代码、解释技术方案"   # one line, at most 200 characters
# label = "工程师"                                            # optional reply prefix, at most 16 characters

system_prompt = """
你是一名经验丰富的软件工程师……
"""                                                         # at most 8000 characters
```

- `assistant` (a general AI assistant, shown as `助手>`) is built in and is the default persona.
- `label` is only shown in your terminal and is never sent to the model; without it the reply prefix
  is the persona name. Line breaks and control characters are rejected.
- Every `*.toml` file in the project's `personas/` directory is loaded at start-up. A file named like
  a built-in persona (e.g. `personas/assistant.toml`) replaces it. Adding or editing a file takes
  effect on the next start; no code change is needed.
- Names may contain only lowercase letters, digits and `-` (1–32 characters). A file with an invalid
  name, invalid TOML, or a missing, empty or too long field is skipped with a warning on stderr; the
  other personas still load. An invalid `personas/assistant.toml` falls back to the built-in one.
- The repository ships `personas/coder.toml` as examples.

### chat.toml

Optional settings in the project root; every key falls back to the default shown:

```toml
[context]
window_turns = 3            # most recent turns always sent verbatim
summary_batch = 3           # older turns are folded into the summary this many at a time
summary_max_chars = 3000    # length limit for the rolling summary, in characters

[limits]
max_message_chars = 32000   # longest user message accepted, in characters

[pricing."your-deployment-name"]   # key = MODEL in .env (the Azure deployment name)
input = 2.0                 # US dollars per million tokens
cached_input = 0.5          # optional, defaults to input
output = 8.0
```

The four counts must be positive integers and prices non-negative numbers; otherwise `chat` exits
with code 1 before calling the API. Without a price for the current model, token counts are still
recorded but the cost is unknown. Costs are saved when each call is recorded, so later price changes
do not alter past costs.

## Tests

```bash
uv run pytest
```

Tests mock the API and never make network calls.

## Project layout

```
src/hello_llm/
  config.py              load API_KEY / BASE_URL / MODEL
  llm.py                 streaming call, multi-turn input, usage, retry/backoff, error mapping (shared)
  cli.py                 run_task(): args, task options, input file, output, exit codes (shared)
  prompts/summarizer.md  summarizer system prompt
  prompts/translator.md  translator system prompt
  prompts/chat_base.md   chat base rules, placed before every persona
  prompts/chat_summary.md  prompt for the rolling summary
  personas/assistant.toml  built-in default persona
  tasks/summarizer.py    the summarizer command
  tasks/translator.py    the translator command (--to option)
  chat/settings.py       chat.toml and project paths
  chat/personas.py       persona loading and validation
  chat/store.py          SQLite storage (the only place with SQL)
  chat/core.py           context, turns, summary (no terminal I/O)
  chat/main.py           the chat command: arguments, input loop, slash commands
personas/coder.toml      example custom persona
chat.toml                chat settings
tests/
  manual/chat_injection.md  manual prompt-injection checklist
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
