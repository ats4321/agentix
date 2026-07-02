# agentix

A minimal but complete **local** AI agent with tool use and persistent memory.
Runs fully on [Ollama](https://ollama.com) — no OpenAI, no cloud, no agent
framework. This *is* the framework: one ReAct loop, five tools, two tiers of
memory, ~700 lines.

## Install

```bash
pipx install agentix        # recommended
# or
pip install agentix
```

Requires Ollama running locally with two models pulled:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text   # used for memory embeddings
```

## Usage

```bash
agentix run "what is 1234 * 5678?"   # one-shot task
agentix chat                         # interactive REPL
agentix memory list                  # show stored long-term memories
agentix memory clear                 # wipe long-term memory
agentix models                       # list available Ollama models
```

Colors in `chat`/`run`: thoughts are **dim grey**, tool calls **yellow**,
tool outputs **blue**, final answers **green**, with a spinner while a tool runs.

## Demo

> `agentix chat` answering a multi-step question that needs web search + Python:

```
you> How many seconds are in the number of days DuckDuckGo says a year has?
💭 I should confirm days-per-year, then compute.
🔧 web_search({'query': 'how many days in a year'})
📥 1. Year - 365.25 days ...
💭 A year is ~365.25 days. Now compute seconds.
🔧 run_python({'code': 'print(365.25 * 24 * 3600)'})
📥 31557600.0
✅ About 31,557,600 seconds (using 365.25 days).
```

*(Replace with a recorded GIF/SVG — ponytail: skipped the asciinema recording;
add when publishing to PyPI.)*

## Architecture — the ReAct loop

```
                 ┌──────────────────────────────────────────┐
                 │  System prompt + tool schemas + memories   │
                 └──────────────────────────────────────────┘
                                    │
        ┌───────────────────────────▼───────────────────────────┐
        │                                                        │
        ▼                                                        │
  ┌───────────┐   JSON   ┌───────────┐   run   ┌──────────────┐  │
  │  Ollama   │ ───────► │  Parse    │ ──────► │  Tool        │  │
  │  (stream) │          │  action   │         │  execution   │  │
  └───────────┘          └───────────┘         └──────────────┘  │
       ▲                       │                      │          │
       │                       │ final_answer         │ observation
       │                       ▼                      │          │
       │                 ┌───────────┐                │          │
       │                 │  Return   │                └──────────┘
       │                 └───────────┘         append to short-term memory
       └─────────────────────────────────────────────────────────┘

  On task completion: LLM summarizes key facts → embed → store in SQLite.
  On new task: retrieve top-3 relevant past memories via cosine similarity.
```

The agent expects the LLM to reply with a single JSON object:

```json
{ "thought": "I need to search for this", "action": "web_search", "args": { "query": "..." } }
```

or, when finished:

```json
{ "thought": "I have enough information", "final_answer": "Here is the answer..." }
```

Malformed JSON triggers one retry with an error message; after two malformed
responses in a row, the raw output is surfaced to the user.

## Tools

| Tool          | Args                    | Description |
|---------------|-------------------------|-------------|
| `shell`       | `command`               | Run a shell command (stdout+stderr, 30s timeout, 4KB cap). Blocks `rm -rf /`, `sudo`, `mkfs`. |
| `web_search`  | `query`                 | DuckDuckGo search (JSON API, HTML fallback). Top 5 results. No API key. |
| `read_file`   | `path`                  | Read a file (fails over 50KB — use `shell` with head/tail). |
| `write_file`  | `path`, `content`       | Write a file, creating parent dirs. |
| `list_dir`    | `path`                  | Tree listing, depth 2. |
| `run_python`  | `code`                  | Execute Python (`python3 -c`, 15s timeout). **Not sandboxed** — see below. |

> **Security note:** `run_python` and `shell` execute with agentix's own
> privileges. There is no sandbox beyond the timeout and a tiny shell blocklist.
> Only run agentix on tasks and models you trust.

## Memory

- **Short-term:** last `N` messages of the session (default 20, `--context-window`).
- **Long-term:** SQLite at `~/.agentix/memory.db`. After a task you can save it;
  the LLM extracts 3–5 key facts, they're embedded with `nomic-embed-text` and
  stored. New tasks retrieve the top-3 most similar past memories (cosine similarity).

```sql
CREATE TABLE memories (
  id INTEGER PRIMARY KEY,
  content TEXT NOT NULL,
  embedding BLOB NOT NULL,   -- numpy array via np.save
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  session_id TEXT
);
```

## Adding custom tools

Tools self-register into a global registry when their module is imported. To add
one, create a `Tool` and `register` it:

```python
from agentix.tools.base import Tool, register

def reverse(text: str) -> str:
    return text[::-1]

register(Tool(
    name="reverse",
    description="Reverse a string.",
    args_schema={"text": {"type": "string", "description": "Text to reverse"}},
    fn=reverse,
))
```

Import your module before running the agent (e.g. from `agentix/tools/__init__.py`
or your own entry point) and the agent will include it in the system prompt
automatically. A tool raises `ToolError` for expected failures; the message is
handed back to the model as an observation so it can adapt.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
